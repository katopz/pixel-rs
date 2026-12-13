//! Model layout, forward, cross-entropy, hand-written backward, AdamW.

#[allow(unused_imports)]
use super::*;

// ───────── model layout ─────────
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Kind {
    Rgb,
    Token,
}

pub(crate) struct Layout {
    pub(crate) kind: Kind,
    pub(crate) v: usize, // vocab (token) or 0
    pub(crate) ffn: usize,
    pub(crate) h: usize,
    pub(crate) heads: usize,
    pub(crate) layers: usize,
    /// RGB only: the k=4 per-channel causal depthwise stem over the packed
    /// byte stream sits before the 3×h embedding (issue 1329 row 3; env
    /// `PIXEL_STEM=dw4`). Off-by-layout: Token layouts never carry it.
    pub(crate) stem: bool,
    pub(crate) offs: Vec<(usize, usize)>, // (start, len) in canonical order
    pub(crate) total: usize,
}

/// Stem depth: taps per channel of the causal depthwise conv.
pub(crate) const STEM_K: usize = 4;

impl Layout {
    pub(crate) fn new(kind: Kind, v: usize, ffn: usize, p: usize, stem: bool) -> Layout {
        Layout::with_layers(kind, v, ffn, p, 2, stem)
    }
    pub(crate) fn with_layers(
        kind: Kind,
        v: usize,
        ffn: usize,
        p: usize,
        layers: usize,
        stem: bool,
    ) -> Layout {
        Layout::full(kind, v, ffn, p, layers, 4, stem)
    }
    pub(crate) fn full(
        kind: Kind,
        v: usize,
        ffn: usize,
        p: usize,
        layers: usize,
        heads: usize,
        stem: bool,
    ) -> Layout {
        let (h, layers) = (64usize, layers);
        let mut offs: Vec<(usize, usize)> = Vec::new();
        let mut cur = 0usize;
        let push = |len: usize, offs: &mut Vec<(usize, usize)>, cur: &mut usize| {
            offs.push((*cur, len));
            *cur += len;
        };
        match kind {
            Kind::Rgb => {
                push(h * 3, &mut offs, &mut cur);
                push(h, &mut offs, &mut cur);
            }
            Kind::Token => {
                push(v * h, &mut offs, &mut cur);
                push(0, &mut offs, &mut cur);
            }
        }
        push(p * h, &mut offs, &mut cur);
        for _ in 0..layers {
            push(h, &mut offs, &mut cur); // ln1w
            push(h, &mut offs, &mut cur); // ln1b
            push(3 * h * h, &mut offs, &mut cur); // qkvw
            push(0, &mut offs, &mut cur); // qkvb (upstream attention_bias=False)
            push(h * h, &mut offs, &mut cur); // projw
            push(0, &mut offs, &mut cur); // projb (upstream attention_bias=False)
            push(h, &mut offs, &mut cur); // ln2w
            push(h, &mut offs, &mut cur); // ln2b
            push(ffn * h, &mut offs, &mut cur); // f1w
            push(ffn, &mut offs, &mut cur); // f1b
            push(h * ffn, &mut offs, &mut cur); // f2w
            push(h, &mut offs, &mut cur); // f2b
        }
        push(h, &mut offs, &mut cur); // lnfw
        push(h, &mut offs, &mut cur); // lnfb
        let heads_out = match kind {
            Kind::Rgb => 3,
            Kind::Token => 1,
        };
        let out_dim = match kind {
            Kind::Rgb => 256,
            Kind::Token => v,
        };
        for _ in 0..heads_out {
            push(out_dim * h, &mut offs, &mut cur); // headw
            push(out_dim, &mut offs, &mut cur); // headb
        }
        if kind == Kind::Rgb {
            // chain-rule channel head: G conditions on R, B on R and G
            push(256 * h, &mut offs, &mut cur); // condition_r
            push(256 * h, &mut offs, &mut cur); // condition_g
            if stem {
                push(3 * STEM_K, &mut offs, &mut cur); // stem dw taps (identity init)
            }
        }
        Layout {
            kind,
            v,
            ffn,
            h,
            heads,
            layers,
            stem: stem && kind == Kind::Rgb,
            offs,
            total: cur,
        }
    }
    /// `PIXEL_STEM=dw4` (exact literal, promote-only) arms the RGB depthwise
    /// stem; every other value — including unset — is the baseline model.
    pub(crate) fn stem_enabled() -> bool {
        std::env::var("PIXEL_STEM").as_deref() == Ok("dw4")
    }
    pub(crate) fn s(&self, i: usize) -> (usize, usize) {
        self.offs[i]
    }
    pub(crate) fn off(&self, i: usize) -> usize {
        self.offs[i].0
    }
}

pub(crate) fn init_params(layout: &Layout, rng: &mut Rng) -> Vec<f32> {
    let layers = layout.layers;
    let mut params = vec![0.0f32; layout.total];
    for (i, &(start, len)) in layout.offs.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let class = if i == 0 {
            'w'
        }
        // embedding weight
        else if i == 1 {
            'z'
        }
        // rgb embedding bias
        else if i == 2 {
            'w'
        }
        // position table
        else if i == 3 + layers * 12 {
            'o'
        }
        // final ln weight
        else if i == 4 + layers * 12 {
            'z'
        }
        // final ln bias
        else {
            if layout.stem && i + 1 == layout.offs.len() {
                // stem dw taps: identity kernel [0, 0, 0, 1] per channel — the
                // arm boots at the baseline model and learns local mixing
                // (the ShortConv zero-init convention, hand-rolled)
                for c in 0..3 {
                    params[start + c * STEM_K + (STEM_K - 1)] = 1.0;
                }
                continue;
            }
            let bi = i - 3;
            if bi < layers * 12 {
                match bi % 12 {
                    0 | 6 => 'o',
                    2 | 4 | 8 | 10 => 'w',
                    _ => 'z',
                }
            } else {
                let hi = i - (5 + layers * 12);
                if hi >= 6 || hi.is_multiple_of(2) {
                    'w'
                } else {
                    'z'
                }
            }
        };
        match class {
            'w' => {
                let w = rng.normal_vec(len, 0.02);
                params[start..start + len].copy_from_slice(&w);
            }
            'o' => {
                params[start..start + len].fill(1.0);
            }
            _ => {}
        }
    }
    params
}

// ───────── forward ─────────
pub(crate) struct BkCache {
    pub(crate) x_in: Vec<f32>,
    pub(crate) n1: Vec<f32>,
    pub(crate) qkv: Vec<f32>,
    pub(crate) probs: Vec<f32>,
    pub(crate) attn: Vec<f32>,
    pub(crate) x_mid: Vec<f32>,
    pub(crate) n2: Vec<f32>,
    /// post-GELU activations (the f2 weight gradient reads these)
    pub(crate) f1: Vec<f32>,
    /// pre-GELU activations (GELU's derivative is a function of its INPUT)
    pub(crate) f1pre: Vec<f32>,
}
pub(crate) struct Cache {
    pub(crate) b: usize,
    pub(crate) t: usize,
    pub(crate) x_final: Vec<f32>,
    pub(crate) blocks: Vec<BkCache>,
    pub(crate) xn: Vec<f32>,
    /// RGB only: green/blue head inputs (xn + E_r[r], + E_g[g]) and the
    /// conditioning bytes per position (observed next pixel; greedy at the end)
    pub(crate) gh: Vec<f32>,
    pub(crate) bh: Vec<f32>,
    pub(crate) rsel: Vec<u8>,
    pub(crate) gsel: Vec<u8>,
    /// RGB + stem only: the depthwise-conv output that fed the embedding GEMM
    /// (its gradient source in backward; empty when the stem is off)
    pub(crate) cx3: Vec<f32>,
}

pub(crate) struct Fwd {
    pub(crate) lg3: [Vec<f32>; 3],
    pub(crate) lg1: Vec<f32>,
    pub(crate) cache: Cache,
}

/// Causal per-channel depthwise conv over the packed [m, 3] byte stream
/// (row-major r,g,b triples; row r's pixel index within its sequence is
/// `r % t`). Tap `j` (oldest→newest) reads the pixel `STEM_K-1-j` positions
/// back; positions before the sequence start contribute nothing (zero left
/// pad — the exact +0 is skipped, finite taps make that bit-neutral).
/// Ascending (row, channel, tap) folds — pinned order. Identity-init taps
/// (`[0,0,0,1]` per channel) make the stem the baseline model at init.
fn stem_conv(l: &Layout, p: &[f32], x3: &[f32], m: usize, t: usize, out: &mut [f32]) {
    let dwi = l.off(l.offs.len() - 1);
    for r in 0..m {
        let back = r % t;
        for c in 0..3 {
            let mut acc = 0.0f32;
            for j in 0..STEM_K {
                let age = STEM_K - 1 - j;
                if age <= back {
                    acc += p[dwi + c * STEM_K + j] * x3[(r - age) * 3 + c];
                }
            }
            out[r * 3 + c] = acc;
        }
    }
}

pub(crate) fn forward(
    l: &Layout,
    p: &[f32],
    x3: &[f32],
    ids: &[u32],
    b: usize,
    t: usize,
    th: usize,
) -> Fwd {
    let h = l.h;
    let heads = l.heads;
    let dh = h / heads;
    let ffn = l.ffn;
    let m = b * t;
    let (emb_w, emb_b) = l.s(0);
    let (pos_i, _) = l.s(2);
    let mut x0 = vec![0.0f32; m * h];
    let mut cx3_cache: Vec<f32> = Vec::new();
    match l.kind {
        Kind::Rgb => {
            if l.stem {
                let mut cx = vec![0.0f32; m * 3];
                stem_conv(l, p, x3, m, t, &mut cx);
                gemm_nt(&cx, &p[emb_w..emb_w + h * 3], m, 3, h, &mut x0, th);
                cx3_cache = cx;
            } else {
                gemm_nt(&x3[..m * 3], &p[emb_w..emb_w + h * 3], m, 3, h, &mut x0, th);
            }
            bias_rows(&mut x0, h, &p[emb_b..emb_b + h]);
        }
        Kind::Token => {
            for r in 0..m {
                let id = ids[r] as usize;
                x0[r * h..(r + 1) * h].copy_from_slice(&p[emb_w + id * h..emb_w + (id + 1) * h]);
            }
        }
    }
    for r in 0..m {
        let pos = r % t;
        bias_rows(
            &mut x0[r * h..(r + 1) * h],
            h,
            &p[pos_i + pos * h..pos_i + (pos + 1) * h],
        );
    }
    let mut blocks: Vec<BkCache> = Vec::with_capacity(l.layers);
    let mut xf = x0;
    for li in 0..l.layers {
        let base = 3 + li * 12;
        let ln1w = l.off(base);
        let ln1b = l.off(base + 1);
        let qkvwi = l.off(base + 2);
        let projwi = l.off(base + 4);
        let ln2w = l.off(base + 6);
        let ln2b = l.off(base + 7);
        let f1wi = l.off(base + 8);
        let f1bi = l.off(base + 9);
        let f2wi = l.off(base + 10);
        let f2bi = l.off(base + 11);
        let x_in = xf;
        let mut n1 = x_in.clone();
        layernorm_fwd(&mut n1, &p[ln1w..ln1w + h], &p[ln1b..ln1b + h], h, 1e-5);
        let mut qkv = vec![0.0f32; m * 3 * h];
        gemm_nt(&n1, &p[qkvwi..qkvwi + 3 * h * h], m, h, 3 * h, &mut qkv, th);
        let mut probs = vec![0.0f32; b * heads * t * t];
        let mut attn = vec![0.0f32; m * h];
        let sq = (dh as f32).sqrt();
        let tp = t.div_ceil(4) * 4;
        // attention as small GEMMs + vector softmax (order-changing pass:
        // S = Q·Kᵀ tiles, the per-key axpy chain is gone; sb is zeroed past
        // the causal prefix so O = P·V adds exact +0 terms outside the mask)
        let mut kt = vec![0.0f32; dh * tp];
        let mut qb = vec![0.0f32; t * dh];
        let mut vb = vec![0.0f32; tp * dh]; // [k=tp][dh]: rows ≥ t stay zero (O = P·V reads k=tp)
        let mut sb = vec![0.0f32; t * tp];
        let mut ob = vec![0.0f32; t * dh];
        for bi in 0..b {
            for hd in 0..heads {
                let off = hd * dh;
                // nn accumulates on its remainder paths: these buffers are
                // reused across (bi, hd), so each pass starts from zero
                sb.fill(0.0);
                ob.fill(0.0);
                gather_t(&qkv, bi, t, h, 1, off, dh, tp, &mut kt);
                gather_rows(&qkv, bi, t, 3 * h, off, dh, &mut qb);
                gather_rows(&qkv, bi, t, 3 * h, 2 * h + off, dh, &mut vb);
                gemm_nn(&qb, &kt, t, dh, tp, &mut sb, 1);
                for pp in 0..t {
                    let srow = &mut sb[pp * tp..pp * tp + tp];
                    for s in srow.iter_mut() {
                        *s /= sq;
                    }
                    softmax_row(&mut srow[..pp + 1]);
                    for z in srow[pp + 1..].iter_mut() {
                        *z = 0.0;
                    }
                    let pb = ((bi * heads + hd) * t + pp) * t;
                    probs[pb..pb + pp + 1].copy_from_slice(&srow[..pp + 1]);
                }
                gemm_nn(&sb, &vb, t, tp, dh, &mut ob, 1);
                for pp in 0..t {
                    let o0 = (bi * t + pp) * h + off;
                    attn[o0..o0 + dh].copy_from_slice(&ob[pp * dh..(pp + 1) * dh]);
                }
            }
        }
        let mut po = vec![0.0f32; m * h];
        gemm_nt(&attn, &p[projwi..projwi + h * h], m, h, h, &mut po, th);
        let mut x_mid = po;
        vadd_slice(&mut x_mid, &x_in);
        let mut n2 = x_mid.clone();
        layernorm_fwd(&mut n2, &p[ln2w..ln2w + h], &p[ln2b..ln2b + h], h, 1e-5);
        let mut f1 = vec![0.0f32; m * ffn];
        gemm_nt(&n2, &p[f1wi..f1wi + ffn * h], m, h, ffn, &mut f1, th);
        bias_rows(&mut f1, ffn, &p[f1bi..f1bi + ffn]);
        let f1pre = f1.clone();
        gelu_inplace(&mut f1);
        let mut f2o = vec![0.0f32; m * h];
        gemm_nt(&f1, &p[f2wi..f2wi + h * ffn], m, ffn, h, &mut f2o, th);
        bias_rows(&mut f2o, h, &p[f2bi..f2bi + h]);
        let mut x_out = x_mid.clone();
        vadd_slice(&mut x_out, &f2o);
        blocks.push(BkCache {
            x_in,
            n1,
            qkv,
            probs,
            attn,
            x_mid,
            n2,
            f1,
            f1pre,
        });
        xf = x_out;
    }
    let lnfw = l.off(3 + l.layers * 12);
    let lnfb = l.off(4 + l.layers * 12);
    let mut xn = xf.clone();
    layernorm_fwd(&mut xn, &p[lnfw..lnfw + h], &p[lnfb..lnfb + h], h, 1e-5);
    let head_base = 5 + l.layers * 12;
    let mut lg3 = [Vec::new(), Vec::new(), Vec::new()];
    let mut lg1 = Vec::new();
    let (mut gh, mut bh, mut rsel, mut gsel) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    match l.kind {
        Kind::Rgb => {
            // p(R,G,B | ctx) = p(R|ctx) p(G|ctx,R) p(B|ctx,R,G) (upstream PR #4):
            // position p conditions G/B on the OBSERVED next pixel p+1 (teacher
            // forcing), the last position on its own greedy R then G.
            let head = |c: usize, x: &[f32]| {
                let hwi = l.off(head_base + c * 2);
                let hbi = l.off(head_base + c * 2 + 1);
                let mut lg = vec![0.0f32; m * 256];
                gemm_nt(x, &p[hwi..hwi + 256 * h], m, h, 256, &mut lg, th);
                bias_rows(&mut lg, 256, &p[hbi..hbi + 256]);
                lg
            };
            let byte_at = |r: usize, pos: usize, ch: usize| -> u8 {
                ((x3[(r * t + pos) * 3 + ch] + 1.0) * 127.5)
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            let pick = |lg: &[f32], ch: usize, row: usize, out: &mut Vec<u8>| {
                for ri in 0..row {
                    for pos in 0..t {
                        let mrow = ri * t + pos;
                        out.push(if pos + 1 < t {
                            byte_at(ri, pos + 1, ch)
                        } else {
                            argmax_row(&lg[mrow * 256..(mrow + 1) * 256]) as u8
                        });
                    }
                }
            };
            let er = l.off(head_base + 6);
            let eg = l.off(head_base + 7);
            let red = head(0, &xn);
            pick(&red, 0, b, &mut rsel);
            gh = xn.clone();
            for (mi, &rv) in rsel.iter().enumerate() {
                let e = er + rv as usize * h;
                vadd_slice(&mut gh[mi * h..(mi + 1) * h], &p[e..e + h]);
            }
            let green = head(1, &gh);
            pick(&green, 1, b, &mut gsel);
            bh = gh.clone();
            for (mi, &gv) in gsel.iter().enumerate() {
                let e = eg + gv as usize * h;
                vadd_slice(&mut bh[mi * h..(mi + 1) * h], &p[e..e + h]);
            }
            let blue = head(2, &bh);
            lg3 = [red, green, blue];
        }
        Kind::Token => {
            let hwi = l.off(head_base);
            let hbi = l.off(head_base + 1);
            lg1 = vec![0.0f32; m * l.v];
            gemm_nt(&xn, &p[hwi..hwi + l.v * h], m, h, l.v, &mut lg1, th);
            bias_rows(&mut lg1, l.v, &p[hbi..hbi + l.v]);
        }
    }
    Fwd {
        lg3,
        lg1,
        cache: Cache {
            b,
            t,
            x_final: xf,
            blocks,
            xn,
            gh,
            bh,
            rsel,
            gsel,
            cx3: cx3_cache,
        },
    }
}

// ───────── CE loss + dlogits ─────────
/// targets: (m_row, class) pairs. scale = 1/(B*T_targets) for training mean, 0 for eval-only.
/// Returns (summed nats, dlogits).
pub(crate) fn cross_entropy(
    l: &Layout,
    fw: &Fwd,
    targets: &[(usize, u32)],
    scale: f32,
) -> (f64, [Vec<f32>; 3], Vec<f32>) {
    let mut nats = 0.0f64;
    let mut dlg3 = [Vec::new(), Vec::new(), Vec::new()];
    let mut dlg1 = Vec::new();
    match l.kind {
        Kind::Rgb => {
            if scale > 0.0 {
                for (d, lg) in dlg3.iter_mut().zip(fw.lg3.iter()) {
                    *d = vec![0.0f32; lg.len()];
                }
            }
            let mut sm = Vec::with_capacity(256);
            for &(m, code) in targets {
                let ch = (code / 256) as usize;
                let cls = (code % 256) as usize;
                let row = &fw.lg3[ch][m * 256..(m + 1) * 256];
                sm.clear();
                sm.extend_from_slice(row);
                softmax_row(&mut sm);
                nats -= (sm[cls] as f64).ln();
                if scale > 0.0 {
                    let d = &mut dlg3[ch][m * 256..(m + 1) * 256];
                    for (dv, &sv) in d.iter_mut().zip(&sm) {
                        *dv += scale * sv;
                    }
                    d[cls] -= scale;
                }
            }
        }
        Kind::Token => {
            if scale > 0.0 {
                dlg1 = vec![0.0f32; fw.lg1.len()];
            }
            let mut sm = Vec::with_capacity(l.v);
            for &(m, class) in targets {
                let row = &fw.lg1[m * l.v..(m + 1) * l.v];
                sm.clear();
                sm.extend_from_slice(row);
                softmax_row(&mut sm);
                nats -= (sm[class as usize] as f64).ln();
                if scale > 0.0 {
                    let d = &mut dlg1[m * l.v..(m + 1) * l.v];
                    for (dv, &sv) in d.iter_mut().zip(&sm) {
                        *dv += scale * sv;
                    }
                    d[class as usize] -= scale;
                }
            }
        }
    }
    (nats, dlg3, dlg1)
}
pub(crate) fn build_targets(
    l: &Layout,
    b: usize,
    t: usize,
    rows: &[Vec<u8>],
    ids_full: &[u32],
    tok: usize,
) -> (Vec<(usize, u32)>, usize) {
    let mut tg = Vec::with_capacity(b);
    match l.kind {
        Kind::Rgb => {
            let n = rows[0].len();
            let tt = n - 3;
            for (r, row) in rows.iter().enumerate().take(b) {
                for ti in 0..tt {
                    let pos = ti / 3;
                    let ch = ti % 3;
                    let byte = row[3 + ti];
                    tg.push((r * t + pos, (ch * 256 + byte as usize) as u32));
                }
            }
            (tg, tt)
        }
        Kind::Token => {
            if l.v == 256 {
                for r in 0..b {
                    for ti in 0..45usize {
                        let p = ti + 2; // logits row predicting position p+1
                        tg.push((r * t + p, ids_full[r * 48 + 3 + ti]));
                    }
                }
                (tg, 45)
            } else {
                let tt = tok - 1;
                for r in 0..b {
                    for ti in 0..tt {
                        tg.push((r * t + ti, ids_full[r * tok + ti + 1]));
                    }
                }
                (tg, tt)
            }
        }
    }
}

// ───────── attention backward ─────────
/// Gather head `off..off+dh` of segment `seg` (0=q,1=k,2=v) for batch row `bi`
/// into a [dh][tp] transposed buffer (tp = t rounded up to 4, padding zeroed).
#[expect(
    clippy::too_many_arguments,
    reason = "POC kernel/driver signature: flat args keep the ported PyTorch call shape readable"
)]
pub(crate) fn gather_t(
    qkv: &[f32],
    bi: usize,
    t: usize,
    h: usize,
    seg: usize,
    off: usize,
    dh: usize,
    tp: usize,
    out: &mut [f32],
) {
    out[..dh * tp].fill(0.0);
    for c in 0..t {
        let base = (bi * t + c) * 3 * h + seg * h + off;
        for i in 0..dh {
            out[i * tp + c] = qkv[base + i];
        }
    }
}

/// Gather head `off..off+dh` of segment offset `seg_off` for batch row `bi`
/// into ROW-major [t][dh] (`stride` = the source's row stride: 3h for qkv, h for dpo).
pub(crate) fn gather_rows(
    v: &[f32],
    bi: usize,
    t: usize,
    stride: usize,
    seg_off: usize,
    dh: usize,
    out: &mut [f32],
) {
    for c in 0..t {
        let src = (bi * t + c) * stride + seg_off;
        out[c * dh..(c + 1) * dh].copy_from_slice(&v[src..src + dh]);
    }
}

pub(crate) fn attn_bwd(
    dpo: &[f32],
    qkv: &[f32],
    probs: &[f32],
    b: usize,
    t: usize,
    h: usize,
    heads: usize,
) -> Vec<f32> {
    let dh = h / heads;
    let invsq = 1.0 / (dh as f32).sqrt();
    let mut dqkv = vec![0.0f32; b * t * 3 * h];
    let tp = t.div_ceil(4) * 4;
    // backward as four small GEMMs over dS/dP + vector row ops (order-changing
    // pass; probs stays zero beyond the causal prefix, so the full-width GEMMs
    // add exact +0 terms outside the mask)
    let mut vt = vec![0.0f32; dh * tp];
    let mut qb = vec![0.0f32; t * dh];
    let mut kb = vec![0.0f32; t * dh];
    let mut dob = vec![0.0f32; t * dh];
    let mut dp = vec![0.0f32; t * tp];
    let mut ds = vec![0.0f32; t * t];
    let mut work = vec![0.0f32; t * dh];
    for bi in 0..b {
        for hd in 0..heads {
            let off = hd * dh;
            // ata zeroes c itself; nn accumulates on remainder paths, so its
            // reused outputs start from zero every pass
            dp.fill(0.0);
            work.fill(0.0);
            gather_t(qkv, bi, t, h, 2, off, dh, tp, &mut vt);
            gather_rows(dpo, bi, t, h, off, dh, &mut dob);
            gather_rows(qkv, bi, t, 3 * h, off, dh, &mut qb);
            gather_rows(qkv, bi, t, 3 * h, h + off, dh, &mut kb);
            // dP[pp][c] = dO[pp]·V[c]
            gemm_nn(&dob, &vt, t, dh, tp, &mut dp, 1);
            for pp in 0..t {
                let prow = &probs[((bi * heads + hd) * t + pp) * t..][..pp + 1];
                let drow = &dp[pp * tp..pp * tp + pp + 1];
                let mut dotsum = 0.0f32;
                for (d, &pr) in drow.iter().zip(prow) {
                    dotsum += d * pr;
                }
                let dsrow = &mut ds[pp * t..pp * t + t];
                for (k, (d, &pr)) in drow.iter().zip(prow).enumerate() {
                    dsrow[k] = pr * (d - dotsum) * invsq;
                }
                for z in dsrow[pp + 1..].iter_mut() {
                    *z = 0.0;
                }
            }
            // dV[c] = Σ_pp P[pp][c]·dO[pp]
            let pbase = (bi * heads + hd) * t * t;
            work.fill(0.0);
            gemm_ata(&probs[pbase..pbase + t * t], &dob, t, t, dh, &mut work, 1);
            for c in 0..t {
                let d0 = (bi * t + c) * 3 * h + 2 * h + off;
                dqkv[d0..d0 + dh].copy_from_slice(&work[c * dh..(c + 1) * dh]);
            }
            // dQ[pp] = Σ_c dS[pp][c]·K[c]  (nn accumulates into zeroed c)
            work.fill(0.0);
            gemm_nn(&ds, &kb, t, t, dh, &mut work, 1);
            for pp in 0..t {
                let q0 = (bi * t + pp) * 3 * h + off;
                dqkv[q0..q0 + dh].copy_from_slice(&work[pp * dh..(pp + 1) * dh]);
            }
            // dK[c] = Σ_pp dS[pp][c]·Q[pp]
            gemm_ata(&ds, &qb, t, t, dh, &mut work, 1);
            for c in 0..t {
                let k0 = (bi * t + c) * 3 * h + h + off;
                dqkv[k0..k0 + dh].copy_from_slice(&work[c * dh..(c + 1) * dh]);
            }
        }
    }
    dqkv
}

// ───────── backward ─────────
#[expect(
    clippy::too_many_arguments,
    reason = "POC kernel/driver signature: flat args keep the ported PyTorch call shape readable"
)]
pub(crate) fn backward(
    l: &Layout,
    p: &[f32],
    cache: &Cache,
    x3: &[f32],
    ids: &[u32],
    dlg3: &[Vec<f32>; 3],
    dlg1: &[f32],
    th: usize,
) -> Vec<f32> {
    let h = l.h;
    let heads = l.heads;
    let ffn = l.ffn;
    let (b, t) = (cache.b, cache.t);
    let m = b * t;
    let mut g = vec![0.0f32; l.total];
    let head_base = 5 + l.layers * 12;
    // heads
    let mut dxn = vec![0.0f32; m * h];
    match l.kind {
        Kind::Rgb => {
            // head c reads xn (R), gh = xn + E_r[r] (G), bh = gh + E_g[g] (B):
            // dbh = dB·W2, dgh = dG·W1 + dbh, dxn = dR·W0 + dgh; the condition
            // rows take dE_g[g] += dbh, dE_r[r] += dgh (ascending position order)
            let inputs = [&cache.xn, &cache.gh, &cache.bh];
            let mut dh_c = [Vec::new(), Vec::new(), Vec::new()];
            for (c, dl) in dlg3.iter().enumerate() {
                let hwi = l.off(head_base + c * 2);
                let hbi = l.off(head_base + c * 2 + 1);
                gemm_ata(dl, inputs[c], m, 256, h, &mut g[hwi..hwi + 256 * h], th);
                let db = colsum(dl, m, 256);
                g[hbi..hbi + 256].copy_from_slice(&db);
                let mut part = vec![0.0f32; m * h];
                gemm_nn(dl, &p[hwi..hwi + 256 * h], m, 256, h, &mut part, th);
                dh_c[c] = part;
            }
            let [d_red, mut d_gh, d_bh] = dh_c;
            let eg = l.off(head_base + 7);
            for (mi, &gv) in cache.gsel.iter().enumerate() {
                let e = eg + gv as usize * h;
                vadd_slice(&mut g[e..e + h], &d_bh[mi * h..(mi + 1) * h]);
            }
            vadd_slice(&mut d_gh, &d_bh);
            let er = l.off(head_base + 6);
            for (mi, &rv) in cache.rsel.iter().enumerate() {
                let e = er + rv as usize * h;
                vadd_slice(&mut g[e..e + h], &d_gh[mi * h..(mi + 1) * h]);
            }
            vadd_slice(&mut dxn, &d_red);
            vadd_slice(&mut dxn, &d_gh);
        }
        Kind::Token => {
            let hwi = l.off(head_base);
            let hbi = l.off(head_base + 1);
            gemm_ata(dlg1, &cache.xn, m, l.v, h, &mut g[hwi..hwi + l.v * h], th);
            let db = colsum(dlg1, m, l.v);
            g[hbi..hbi + l.v].copy_from_slice(&db);
            gemm_nn(dlg1, &p[hwi..hwi + l.v * h], m, l.v, h, &mut dxn, th);
        }
    }
    // final LN
    let lnf = 3 + l.layers * 12;
    let lnfwi = l.off(lnf);
    let lnfbi = l.off(lnf + 1);
    let mut dlnfw = vec![0.0f32; h];
    let mut dlnfb = vec![0.0f32; h];
    let dx_out = layernorm_bwd(
        &cache.x_final,
        &p[lnfwi..lnfwi + h],
        &dxn,
        h,
        1e-5,
        &mut dlnfw,
        &mut dlnfb,
    );
    g[lnfwi..lnfwi + h].copy_from_slice(&dlnfw);
    g[lnfbi..lnfbi + h].copy_from_slice(&dlnfb);
    // blocks in reverse
    let mut dx = dx_out;
    for li in (0..l.layers).rev() {
        let base = 3 + li * 12;
        let ln1wi = l.off(base);
        let ln1bi = l.off(base + 1);
        let qkvwi = l.off(base + 2);
        let projwi = l.off(base + 4);
        let ln2wi = l.off(base + 6);
        let ln2bi = l.off(base + 7);
        let f1wi = l.off(base + 8);
        let f1bi = l.off(base + 9);
        let f2wi = l.off(base + 10);
        let f2bi = l.off(base + 11);
        let bc = &cache.blocks[li];
        let df2o = &dx;
        // f2
        gemm_ata(df2o, &bc.f1, m, h, ffn, &mut g[f2wi..f2wi + h * ffn], th);
        let db = colsum(df2o, m, h);
        g[f2bi..f2bi + h].copy_from_slice(&db);
        let mut dg1 = vec![0.0f32; m * ffn];
        gemm_nn(df2o, &p[f2wi..f2wi + h * ffn], m, h, ffn, &mut dg1, th);
        gelu_grad(&bc.f1pre, &mut dg1);
        let mut dx_mid = dx;
        gemm_ata(&dg1, &bc.n2, m, ffn, h, &mut g[f1wi..f1wi + ffn * h], th);
        let db1 = colsum(&dg1, m, ffn);
        g[f1bi..f1bi + ffn].copy_from_slice(&db1);
        let mut dn2 = vec![0.0f32; m * h];
        gemm_nn(&dg1, &p[f1wi..f1wi + ffn * h], m, ffn, h, &mut dn2, th);
        let mut dln2w = vec![0.0f32; h];
        let mut dln2b = vec![0.0f32; h];
        let dxm2 = layernorm_bwd(
            &bc.x_mid,
            &p[ln2wi..ln2wi + h],
            &dn2,
            h,
            1e-5,
            &mut dln2w,
            &mut dln2b,
        );
        vadd_slice(&mut dx_mid, &dxm2);
        g[ln2wi..ln2wi + h].copy_from_slice(&dln2w);
        g[ln2bi..ln2bi + h].copy_from_slice(&dln2b);
        // out-proj: po = attn · projw (no bias); dpo = dx_mid
        gemm_ata(
            &dx_mid,
            &bc.attn,
            m,
            h,
            h,
            &mut g[projwi..projwi + h * h],
            th,
        );
        let mut dattn = vec![0.0f32; m * h];
        gemm_nn(&dx_mid, &p[projwi..projwi + h * h], m, h, h, &mut dattn, th);
        let dqkv = attn_bwd(&dattn, &bc.qkv, &bc.probs, b, t, h, heads);
        gemm_ata(
            &dqkv,
            &bc.n1,
            m,
            3 * h,
            h,
            &mut g[qkvwi..qkvwi + 3 * h * h],
            th,
        );
        let mut dn1 = vec![0.0f32; m * h];
        gemm_nn(
            &dqkv,
            &p[qkvwi..qkvwi + 3 * h * h],
            m,
            3 * h,
            h,
            &mut dn1,
            th,
        );
        let mut dln1w = vec![0.0f32; h];
        let mut dln1b = vec![0.0f32; h];
        let mut dx_blk = layernorm_bwd(
            &bc.x_in,
            &p[ln1wi..ln1wi + h],
            &dn1,
            h,
            1e-5,
            &mut dln1w,
            &mut dln1b,
        );
        vadd_slice(&mut dx_blk, &dx_mid);
        g[ln1wi..ln1wi + h].copy_from_slice(&dln1w);
        g[ln1bi..ln1bi + h].copy_from_slice(&dln1b);
        dx = dx_blk;
    }
    // pos + embedding (consume dx AFTER all blocks)
    let (pos_i, pos_len) = l.s(2);
    let mut dpos = vec![0.0f32; pos_len];
    for r in 0..m {
        let pos = r % t;
        for j in 0..h {
            dpos[pos * h + j] += dx[r * h + j];
        }
    }
    g[pos_i..pos_i + pos_len].copy_from_slice(&dpos);
    let emb_w = l.off(0);
    let emb_b = l.off(1);
    match l.kind {
        Kind::Rgb => {
            if l.stem {
                // the embedding GEMM read the conv output: d(emb_w) = dxᵀ·cx3,
                // d(conv out) = dx·emb_wᵀ, then the taps take it from there
                gemm_ata(&dx, &cache.cx3, m, h, 3, &mut g[emb_w..emb_w + h * 3], th);
                let mut dinp = vec![0.0f32; m * 3];
                gemm_nt(&dx, &p[emb_w..emb_w + h * 3], m, h, 3, &mut dinp, th);
                let dwi = l.off(l.offs.len() - 1);
                for r in 0..m {
                    let back = r % t;
                    for c in 0..3 {
                        let g_out = dinp[r * 3 + c];
                        for j in 0..STEM_K {
                            let age = STEM_K - 1 - j;
                            if age <= back {
                                g[dwi + c * STEM_K + j] += g_out * x3[(r - age) * 3 + c];
                            }
                        }
                    }
                }
            } else {
                gemm_ata(&dx, x3, m, h, 3, &mut g[emb_w..emb_w + h * 3], th);
            }
            let db = colsum(&dx, m, h);
            g[emb_b..emb_b + h].copy_from_slice(&db);
        }
        Kind::Token => {
            for r in 0..m {
                let id = ids[r] as usize;
                let d0 = emb_w + id * h;
                for j in 0..h {
                    g[d0 + j] += dx[r * h + j];
                }
            }
        }
    }
    g
}

// ───────── AdamW ─────────
pub(crate) fn adamw_step(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    step: u64,
    lr: f32,
) {
    let (b1, b2, eps, wd) = (0.9f32, 0.999f32, 1e-8f32, 0.01f32);
    let bc1 = 1.0 - b1.powi(step as i32);
    let bc2 = 1.0 - b2.powi(step as i32);
    let dec = 1.0 - lr * wd;
    let c1 = 1.0 - b1;
    let c2 = 1.0 - b2;
    let t0 = Instant::now();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let (b1v, b2v) = (vdupq_n_f32(b1), vdupq_n_f32(b2));
        let (c1v, c2v) = (vdupq_n_f32(c1), vdupq_n_f32(c2));
        let (bc1v, bc2v) = (vdupq_n_f32(bc1), vdupq_n_f32(bc2));
        let (lrv, epsv, decv) = (vdupq_n_f32(lr), vdupq_n_f32(eps), vdupq_n_f32(dec));
        let n = params.len();
        let mut i = 0;
        while i + 4 <= n {
            let gr = vld1q_f32(grads.as_ptr().add(i));
            let pv = vmulq_f32(vld1q_f32(params.as_ptr().add(i)), decv);
            let mv = vfmaq_f32(vmulq_f32(gr, c1v), vld1q_f32(m.as_ptr().add(i)), b1v);
            let vv = vfmaq_f32(
                vmulq_f32(vmulq_f32(gr, gr), c2v),
                vld1q_f32(v.as_ptr().add(i)),
                b2v,
            );
            let t1 = vmulq_f32(vdivq_f32(mv, bc1v), lrv);
            let t2 = vaddq_f32(vsqrtq_f32(vdivq_f32(vv, bc2v)), epsv);
            let pv = vsubq_f32(pv, vdivq_f32(t1, t2));
            vst1q_f32(params.as_mut_ptr().add(i), pv);
            vst1q_f32(m.as_mut_ptr().add(i), mv);
            vst1q_f32(v.as_mut_ptr().add(i), vv);
            i += 4;
        }
        for j in i..n {
            let gr = grads[j];
            params[j] *= dec;
            m[j] = b1 * m[j] + c1 * gr;
            v[j] = b2 * v[j] + c2 * gr * gr;
            params[j] -= lr * (m[j] / bc1) / ((v[j] / bc2).sqrt() + eps);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..params.len() {
        let gr = grads[i];
        params[i] *= dec;
        m[i] = b1 * m[i] + c1 * gr;
        v[i] = b2 * v[i] + c2 * gr * gr;
        params[i] -= lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
    }
    ph_add(&PH_ADAMW, t0);
}

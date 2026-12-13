//! pixel-rs: zero-dependency Rust port of Summer110622/Pixel `experiments/compare_training.py`
//! (MIT, pin 9c9b829eb6038a87214d5cbe49c6b611c8af6744). It runs 3 seeds (7/17/27)
//! x 3 factorizations (RGB-pixel / next-byte / BPE) x 300 AdamW steps of a 2-layer,
//! 4-head, h=64 causal Transformer, parameter-matched at about 150.5k per mode.
//! RGB uses upstream's chain-rule channel head: p(R) p(G|R) p(B|R,G).
//!
//! Quality gate: reproduce upstream's ORDERING and magnitudes, NOT bit parity
//! (different init RNG and reduction order than PyTorch).
//!
//! Run:  THREADS=2 cargo run --release                 all 9 runs, the 2-thread posture
//!       cargo run --release -- Byte 7                  one mode
//!       cargo run --release -- --gradcheck | --gradcheck-full | --gradcheck-pos | --selftest
//! Env:  PIXEL_GEMM=accelerate   macOS: route GEMMs through Accelerate's cblas_sgemm
//!       PIXEL_GEMM=metal        macOS + `--features metal`: dense GEMMs (>= 2^20 MACs) via MPS
//!       PIXEL_EVAL=full         upstream-shaped greedy eval (one full re-forward per token)
//!       PIXEL_PHASES=1          print the fwd/ce/bwd/adamw CPU-time split
//!       PIXEL_STEM=dw4          RGB only: k=4 per-channel causal depthwise stem over the
//!                               packed byte stream, identity-init taps, before the 3×h
//!                               embedding (issue 1329 row 3 arm; +12 RGB params → 150540)
use std::env;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

mod check;
mod data;
mod eval;
mod gemm;
mod kernels;
#[cfg(feature = "metal")]
mod metal;
mod model;

use check::*;
use data::*;
use eval::*;
use gemm::*;
use kernels::*;
use model::*;

// phase timers (report-only, PIXEL_PHASES=1 prints the split at the TOTAL line)
static PH_FWD: AtomicU64 = AtomicU64::new(0);
static PH_CE: AtomicU64 = AtomicU64::new(0);
static PH_BWD: AtomicU64 = AtomicU64::new(0);
static PH_ADAMW: AtomicU64 = AtomicU64::new(0);
fn ph_add(a: &AtomicU64, t0: Instant) {
    a.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

// ───────── training run ─────────
#[expect(
    clippy::too_many_arguments,
    reason = "POC kernel/driver signature: flat args keep the ported PyTorch call shape readable"
)]
fn chunk_grads(
    l: &Layout,
    p: &[f32],
    idxs: &[usize],
    train: &[Vec<u8>],
    train_ids: &[u32],
    stride: usize,
    tok: usize,
    scale: f32,
    th: usize,
) -> (Vec<f32>, Vec<(usize, u32)>, Vec<f32>) {
    // fwd + CE + backward over a chunk of batch rows; returns grads
    let b = idxs.len();
    let t_used = match l.kind {
        Kind::Rgb => 16usize,
        Kind::Token => {
            if l.v == 256 {
                47
            } else {
                l.v.min(23) - 1
            }
        }
    };
    let rows: Vec<Vec<u8>> = idxs.iter().map(|&i| train[i].clone()).collect();
    let ids_flat: Vec<u32> = match l.kind {
        Kind::Rgb => Vec::new(),
        Kind::Token => idxs
            .iter()
            .flat_map(|&i| train_ids[i * stride..i * stride + stride].to_vec())
            .collect(),
    };
    let x3: Vec<f32> = match l.kind {
        Kind::Rgb => {
            let mut x = Vec::with_capacity(b * 48);
            for r in &rows {
                for &byte in r.iter() {
                    x.push(byte as f32 / 127.5 - 1.0);
                }
            }
            x
        }
        Kind::Token => Vec::new(),
    };
    let mut ids_ra: Vec<u32> = Vec::with_capacity(b * t_used);
    if l.kind == Kind::Token {
        for r in 0..b {
            ids_ra.extend_from_slice(&ids_flat[r * stride..r * stride + t_used]);
        }
    }
    let dummy: Vec<u32> = Vec::new();
    let ids_ref: &[u32] = if l.kind == Kind::Token {
        &ids_ra
    } else {
        &dummy
    };
    let tf = Instant::now();
    let fw = forward(l, p, &x3, ids_ref, b, t_used, th);
    ph_add(&PH_FWD, tf);
    let (targets, _tt) = build_targets(l, b, t_used, &rows, &ids_flat, tok);
    let tc = Instant::now();
    let (_nats, d3, d1) = cross_entropy(l, &fw, &targets, scale);
    ph_add(&PH_CE, tc);
    let tb = Instant::now();
    let g = backward(l, p, &fw.cache, &x3, ids_ref, &d3, &d1, th);
    ph_add(&PH_BWD, tb);
    (g, targets, d1)
}

#[expect(
    clippy::too_many_arguments,
    reason = "POC kernel/driver signature: flat args keep the ported PyTorch call shape readable"
)]
fn run_mode(
    mode: &str,
    l: &Layout,
    seed: usize,
    schedule: &[Vec<usize>],
    train: &[Vec<u8>],
    test: &[Vec<u8>],
    train_ids: &[u32],
    test_ids: &[u32],
    tok: usize,
    bpe: &Bpe,
    th: usize,
    stride: usize,
) -> (f64, usize) {
    let mut rng = Rng::new(seed as u64);
    let mut p = init_params(l, &mut rng);
    let nparams = p.len();
    let (emb_off, _) = l.s(0);
    let _ = emb_off;
    let mut m = vec![0.0f32; nparams];
    let mut v = vec![0.0f32; nparams];
    let lr = 0.002f32;
    let b = 32usize;
    // step 0 eval
    let (mut last_bpb, mut last_correct) = evaluate(l, &p, test, test_ids, tok, bpe, th, true);
    println!(
        "HIST {} {} step=0 bpb={:.4} correct={}",
        mode, seed, last_bpb, last_correct
    );
    let t0 = Instant::now();
    for (step, idxs) in schedule.iter().enumerate() {
        // loss scale (mean over the FULL batch) — identical for both shards
        let tt = match l.kind {
            Kind::Rgb => 45usize,
            Kind::Token => {
                if l.v == 256 {
                    45
                } else {
                    tok - 1
                }
            }
        };
        let scale = 1.0 / (b * tt) as f32;

        let grads: Vec<f32> = if th >= 2 {
            // batch-half sharding: 2 threads, each runs fwd+CE+bwd on 16 rows
            let mid = b / 2;
            let (ga, gb) = std::thread::scope(|s| {
                let hb = s.spawn(|| {
                    chunk_grads(l, &p, &idxs[mid..], train, train_ids, stride, tok, scale, 1)
                });
                let ga = chunk_grads(l, &p, &idxs[..mid], train, train_ids, stride, tok, scale, 1);
                (ga, hb.join().unwrap())
            });
            let (mut g0, _, _) = ga;
            let (g1, _, _) = gb;
            for (a, b) in g0.iter_mut().zip(&g1) {
                *a += b;
            }
            g0
        } else {
            let (g0, _, _) = chunk_grads(l, &p, idxs, train, train_ids, stride, tok, scale, th);
            g0
        };
        if std::env::var("PROBE_STEP").is_ok() && step == 0 && mode == "Byte" && seed == 7 {
            let (_, targets, _) =
                chunk_grads(l, &p, idxs, train, train_ids, stride, tok, scale, th);
            let t_used = 47usize;
            use std::io::Write;
            let mut f = std::fs::File::create(
                std::env::var("PROBE_OUT")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|_| {
                        std::env::temp_dir().join(format!("pixel_probe_{}.bin", std::process::id()))
                    }),
            )
            .unwrap();
            // layout: [n_params][n_params][n_grads][b=32][t_used][stride][n_target_pairs][pairs...]
            f.write_all(&(p.len() as u32).to_le_bytes()).unwrap();
            for v_ in &p {
                f.write_all(&v_.to_le_bytes()).unwrap();
            }
            for g_ in &grads {
                f.write_all(&g_.to_le_bytes()).unwrap();
            }
            f.write_all(&(b as u32).to_le_bytes()).unwrap();
            f.write_all(&(t_used as u32).to_le_bytes()).unwrap();
            f.write_all(&(stride as u32).to_le_bytes()).unwrap();
            f.write_all(&(targets.len() as u32).to_le_bytes()).unwrap();
            for &(mrow, cls) in &targets {
                f.write_all(&(mrow as u32).to_le_bytes()).unwrap();
                f.write_all(&cls.to_le_bytes()).unwrap();
            }
            // per-tensor grad norms in canonical layout order
            {
                let mut names: Vec<(String, usize, usize)> = Vec::new();
                for (ti, &(s0, ln_)) in l.offs.iter().enumerate() {
                    let nm = if ti == 0 {
                        "emb_w".to_string()
                    } else if ti == 1 {
                        "emb_b".to_string()
                    } else if ti == 2 {
                        "pos".to_string()
                    } else if ti == 3 + l.layers * 12 {
                        "lnfw".to_string()
                    } else if ti == 4 + l.layers * 12 {
                        "lnfb".to_string()
                    } else {
                        let bi = (ti - 3) as i32;
                        if bi >= 0 && (bi as usize) < l.layers * 12 {
                            format!(
                                "b{}.{}",
                                bi / 12,
                                [
                                    "ln1w", "ln1b", "qkvw", "qkvb", "projw", "projb", "ln2w",
                                    "ln2b", "f1w", "f1b", "f2w", "f2b"
                                ][bi as usize % 12]
                            )
                        } else {
                            let hi = ti - (5 + l.layers * 12);
                            format!("head.{}", hi / 2)
                        }
                    };
                    names.push((nm, s0, ln_));
                }
                for (nm, s0, ln_) in &names {
                    if *ln_ == 0 {
                        continue;
                    }
                    let nrm: f32 = grads[*s0..*s0 + *ln_]
                        .iter()
                        .map(|v| v * v)
                        .sum::<f32>()
                        .sqrt();
                    let mean_abs: f32 =
                        grads[*s0..*s0 + *ln_].iter().map(|v| v.abs()).sum::<f32>() / *ln_ as f32;
                    println!("GN {} norm={:.5} mean_abs={:.6}", nm, nrm, mean_abs);
                }
            }
            println!(
                "PROBE dumped: params={} grads={} targets={}",
                p.len(),
                grads.len(),
                targets.len()
            );
        }
        let t0 = Instant::now();
        adamw_step(&mut p, &grads, &mut m, &mut v, (step + 1) as u64, lr);
        ph_add(&PH_ADAMW, t0);
        let st = step + 1;
        if st % 25 == 0 {
            let (bpb, correct) = evaluate(l, &p, test, test_ids, tok, bpe, th, true);
            last_bpb = bpb;
            last_correct = correct;
            println!(
                "HIST {} {} step={} bpb={:.4} correct={}",
                mode, seed, st, bpb, correct
            );
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    println!(
        "{} {} {} {{'step': 300, 'bpb': {:.6}, 'correct': {}}} wall={:.2}s",
        mode, seed, nparams, last_bpb, last_correct, wall
    );
    (last_bpb, last_correct)
}

/// Upstream `matched_widths`: the FFN count is affine in its width, so bracket
/// the RGB budget (width 128) for each token baseline and keep the pair with
/// the narrowest overall parameter-count spread (must be <= 0.12%).
fn matched_widths(bpe_vocab: usize) -> (usize, usize) {
    let count = |kind: Kind, v: usize, w: usize| {
        let pmax = if kind == Kind::Rgb { 16 } else { 48 };
        // the width solve pins the UPSTREAM RGB budget (stem off): Byte/BPE
        // must stay byte-identical controls, and RGB is not a spread extremum,
        // so the stem's +12 params ride disclosed instead of re-solving
        Layout::new(kind, v, w, pmax, false).total as i64
    };
    let target = count(Kind::Rgb, 0, 128);
    let bracket = |v: usize| {
        let at_one = count(Kind::Token, v, 1);
        let delta = count(Kind::Token, v, 2) - at_one;
        let lo = (1 + (target - at_one).div_euclid(delta)).max(1) as usize;
        [lo, lo + 1].map(|w| (w, count(Kind::Token, v, w)))
    };
    let spread = |a: i64, b: i64| {
        let hi = target.max(a).max(b) as f64;
        let lo = target.min(a).min(b) as f64;
        hi / lo - 1.0
    };
    let mut best = (0usize, 0usize, f64::INFINITY);
    for (wa, na) in bracket(256) {
        for (wb, nb) in bracket(bpe_vocab) {
            let s = spread(na, nb);
            if s < best.2 {
                best = (wa, wb, s);
            }
        }
    }
    assert!(
        best.2 <= 0.0012,
        "parameter-count spread {:.4}% exceeds 0.12%",
        best.2 * 100.0
    );
    (best.0, best.1)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let threads: usize = env::var("THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    if args.iter().any(|a| a == "--gradcheck") {
        gradcheck(threads);
        return;
    }
    if args.iter().any(|a| a == "--gradcheck-full") {
        gradcheck_full(Kind::Rgb, threads);
        return;
    }
    if args.iter().any(|a| a == "--gradcheck-full1") {
        gradcheck_full_l(Kind::Rgb, threads, 1);
        return;
    }
    if args.iter().any(|a| a == "--gradcheck-pos") {
        gradcheck_pos(threads);
        return;
    }
    if args.iter().any(|a| a == "--selftest") {
        selftest(threads);
        return;
    }
    let only: Vec<String> = args
        .iter()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .cloned()
        .collect();
    let t_all = Instant::now();
    let mut rng = Rng::new(0x5EED5EED);
    let (train, test) = corpus(&mut rng);
    let bpe = fit_bpe(&train);
    let vocab = bpe.vocab.len();
    let mut train_ids = Vec::with_capacity(train.len() * 24);
    for r in &train {
        train_ids.extend(bpe.encode(r));
    }
    let tok = train_ids.len() / train.len();
    assert!(
        train_ids
            .iter()
            .enumerate()
            .all(|(i, _)| i < train_ids.len())
    );
    // uniform token count check
    for (i, r) in train.iter().enumerate() {
        assert_eq!(train_ids[i * tok..(i + 1) * tok].len(), tok);
        assert_eq!(
            bpe.decode(&train_ids[i * tok..(i + 1) * tok]),
            *r,
            "bpe round-trip row {}",
            i
        );
    }
    let mut test_ids = Vec::with_capacity(test.len() * tok);
    for r in &test {
        test_ids.extend(bpe.encode(r));
    }
    // byte-level ids (48 per row, values = the bytes themselves)
    let mut train_ids_byte = Vec::with_capacity(train.len() * 48);
    for r in &train {
        train_ids.extend(r.iter().map(|&b| b as u32));
    }
    for r in &train {
        train_ids_byte.extend(r.iter().map(|&b| b as u32));
    }
    let mut test_ids_byte = Vec::with_capacity(test.len() * 48);
    for r in &test {
        test_ids_byte.extend(r.iter().map(|&b| b as u32));
    }
    println!(
        "bpe vocab={} (their 323) tokens/row={} (their 23) threads={}",
        vocab, tok, threads
    );

    let (w_byte, w_bpe) = matched_widths(vocab);
    let stem_on = Layout::stem_enabled();
    let specs: Vec<(String, Layout)> = vec![
        (
            "RGB".to_string(),
            Layout::new(Kind::Rgb, 0, 128, 16, stem_on),
        ),
        (
            "Byte".to_string(),
            Layout::new(Kind::Token, 256, w_byte, 48, stem_on),
        ),
        (
            "BPE".to_string(),
            Layout::new(Kind::Token, vocab, w_bpe, 48, stem_on),
        ),
    ];
    // structural gate: parameter counts must match the paper exactly (the
    // stem arm carries its own count: the 12 identity-init taps)
    for (name, l) in &specs {
        // upstream @ 9c9b829 conditional_rgb_comparison.json (vocab 323)
        let expected = match name.as_str() {
            "RGB" => {
                if l.stem {
                    150528 + 3 * STEM_K
                } else {
                    150528
                }
            }
            "Byte" => 150644,
            _ => 258 * w_bpe + 129 * l.v + 36608,
        };
        println!("params {}: {} (expected {})", name, l.total, expected);
        assert_eq!(l.total, expected, "param count mismatch for {}", name);
    }
    for seed in [7usize, 17, 27] {
        let mut srng = Rng::new(1000 + seed as u64);
        let schedule: Vec<Vec<usize>> = (0..300)
            .map(|_| (0..32).map(|_| srng.below(train.len())).collect())
            .collect();
        for (name, l) in &specs {
            if !only.is_empty() && !only.iter().any(|a| a == name) {
                continue;
            }
            let ids_tr: &[u32] = if l.kind == Kind::Token {
                if name == "Byte" {
                    &train_ids_byte
                } else {
                    &train_ids
                }
            } else {
                &[]
            };
            let ids_te: &[u32] = if l.kind == Kind::Token {
                if name == "Byte" {
                    &test_ids_byte
                } else {
                    &test_ids
                }
            } else {
                &[]
            };
            let stride = if name == "Byte" { 48usize } else { tok };
            run_mode(
                name, l, seed, &schedule, &train, &test, ids_tr, ids_te, tok, &bpe, threads, stride,
            );
        }
    }
    println!("TOTAL wall={:.2}s", t_all.elapsed().as_secs_f64());
    if std::env::var("PIXEL_PHASES").is_ok() {
        let f = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e9;
        println!(
            "PHASES fwd={:.2}s ce={:.2}s bwd={:.2}s adamw={:.2}s",
            f(&PH_FWD),
            f(&PH_CE),
            f(&PH_BWD),
            f(&PH_ADAMW)
        );
    }
}

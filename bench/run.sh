#!/bin/sh
# Reproduce the head-to-head: upstream PyTorch (unmodified) vs pixel-rs, interleaved.
# Needs: cargo, git, uv (https://docs.astral.sh/uv/). Usage: sh bench/run.sh [rounds]
set -eu
ROUNDS="${1:-5}"
PIN=9c9b829eb6038a87214d5cbe49c6b611c8af6744
HERE="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${PIXEL_BENCH_DIR:-$HERE/target/bench}"
mkdir -p "$WORK"
cargo build --release --manifest-path "$HERE/Cargo.toml"
RS="$HERE/target/release/pixel-rs"
[ -d "$WORK/Pixel" ] || git clone -q https://github.com/Summer110622/Pixel.git "$WORK/Pixel"
git -C "$WORK/Pixel" fetch -q origin && git -C "$WORK/Pixel" checkout -q "$PIN"
[ -x "$WORK/py/bin/python" ] || uv venv -q --python 3.14 "$WORK/py"
uv pip install -q --python "$WORK/py/bin/python" torch==2.15.0 transformers==5.27.0 tokenizers==0.23.3 numpy
PY="$WORK/py/bin/python"
REF="$HERE/bench/run_ref.py"
export THREADS=2 VECLIB_MAXIMUM_THREADS=1
OUT="$HERE/bench/results.csv"
echo "arm,round,real,user,sys" > "$OUT"
t() { /usr/bin/time -p "$@" > /dev/null 2> "$WORK/.t"
      awk -v n="$ARM" -v r="$R" '/^real/{re=$2}/^user/{us=$2}/^sys/{sy=$2}END{printf "%s,%s,%s,%s,%s\n",n,r,re,us,sy}' "$WORK/.t" | tee -a "$OUT"; }
R=1
while [ "$R" -le "$ROUNDS" ]; do
  ARM=pytorch t "$PY" -I "$REF" "$WORK/Pixel" --no-plot --output-dir "$WORK/torch_out"
  ARM=rust_neon t "$RS"
  ARM=rust_neon_fulleval t env PIXEL_EVAL=full "$RS"
  if [ "$(uname -s)" = Darwin ]; then ARM=rust_accelerate t env PIXEL_GEMM=accelerate "$RS"; fi
  R=$((R + 1))
done
echo "wrote $OUT. Render: python3 bench/chart.py bench/results.csv bench/ \"<box description>\""

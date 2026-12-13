#!/bin/sh
# Wall census for the PIXEL_STEM=dw4 arm vs baseline (issue 1329 row 3 —
# bench 1317's deferred leg). Interleaved arm-major rounds, /usr/bin/time -p,
# RGB cells only (the arm is RGB-scoped; Byte/BPE are the bit-exact controls
# proven in 1317 and carry no timing interest). REFUSES (exit 3) on a
# contended box or off AC — walls need a quiet, powered bench.
set -eu

cores=$(sysctl -n hw.ncpu)
load1=$(sysctl -n vm.loadavg | cut -d ' ' -f2)
cap=$((cores / 4))
if [ "${load1%%.*}" -ge "$cap" ]; then
    echo "CENSUS REFUSED: load $load1 >= $cap on $cores cores — contention poisons walls" >&2
    exit 3
fi
ac=$(pmset -g batt 2>/dev/null | grep -o 'AC Power' || true)
if [ -z "$ac" ]; then
    echo "CENSUS REFUSED: not on AC power" >&2
    exit 3
fi
echo "PROVENANCE host=$(hostname -s) cores=$cores load=$load1 power=AC date=$(date -u '+%FT%TZ')"

# warm the build once so rounds measure the cells, not the compiler
cargo build --release --quiet

rounds=3
r=1
while [ "$r" -le "$rounds" ]; do
    for arm in base dw4; do
        if [ "$arm" = dw4 ]; then
            PIXEL_STEM=dw4 THREADS=2 /usr/bin/time -p cargo run --release --quiet -- RGB 2>&1 |
                awk -v a="$arm" -v rnd="$r" '/^RGB /{print "ROW", rnd, a, $0} /^(real|user|sys)/{print "TIME", rnd, a, $0}'
        else
            THREADS=2 /usr/bin/time -p cargo run --release --quiet -- RGB 2>&1 |
                awk -v a="$arm" -v rnd="$r" '/^RGB /{print "ROW", rnd, a, $0} /^(real|user|sys)/{print "TIME", rnd, a, $0}'
        fi
    done
    r=$((r + 1))
done
echo "CENSUS DONE"

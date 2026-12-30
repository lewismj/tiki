#!/bin/bash
# Self-play datagen on Linux (the kit from scripts/datagen/make-kit.sh): tiki at a fixed depth from the
# UHO book (+2 random plies, openings beyond +-400 cp skipped), one low-priority process per core, each
# writing its own uho-d<depth>-s<seed>.bin into the data directory. The Linux twin of
# F:\datagen\run-datagen.bat.
#     ./run-datagen.sh --seed-base 1000000              # all cores, depth 12, into ./data
#     ./run-datagen.sh --seed-base 2000000 -p 30 --dir /mnt/vol/datagen
# Stop with ./stop-datagen.sh, progress with ./status-datagen.sh. Restart any time: every start takes the
# next batch number from <dir>/next-batch.txt, and its seeds are seed-base + batch*1000 + 1..processes, so
# no game is repeated. Give every machine its own --seed-base (the Windows runs use seeds below 10000):
# the same seed and book play the same games. Positions of a game are written when it ends, so stopping
# loses only the games in progress; a record cut off by the stop is trimmed at the next start.
# The processes keep running after logout (setsid + nohup).
set -euo pipefail

kit=$(cd "$(dirname "$0")" && pwd)
dir=$kit/data
processes=$(nproc)
depth=12
games=1000000
seed_base=
arch=
syzygy=
books=("$kit"/book/*.epd)
book=${books[0]}

usage() { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
    case $1 in
        --seed-base) seed_base=$2; shift ;;
        -p|--processes) processes=$2; shift ;;
        -d|--depth) depth=$2; shift ;;
        --games) games=$2; shift ;;
        --dir) dir=$2; shift ;;
        --arch) arch=$2; shift ;;
        --book) book=$2; shift ;;
        --syzygy) syzygy=$2; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
[ -n "$seed_base" ] || { echo "Give --seed-base (a different one on every machine, e.g. 1000000, 2000000)." >&2; exit 2; }
[ "$processes" -ge 1 ] && [ "$processes" -le 999 ] || { echo "--processes must be 1-999" >&2; exit 2; }
[ -f "$book" ] || { echo "Book not found: $book" >&2; exit 1; }
mkdir -p "$dir"
dir=$(cd "$dir" && pwd)

if [ -f "$dir/datagen.pids" ] && xargs -r ps -o pid= -p < "$dir/datagen.pids" > /dev/null 2>&1; then
    echo "Datagen is already running in $dir: run ./stop-datagen.sh first." >&2
    exit 1
fi

# The fastest CPU level whose binary runs here and benches to the signature recorded when the kit was built.
# PEXT (bmi2 and above) is microcoded and slow on AMD before Zen 3 (family 25).
vendor=$(grep -m 1 '^vendor_id' /proc/cpuinfo | sed 's/^[^:]*: //')
family=$(grep -m 1 '^cpu family' /proc/cpuinfo | sed 's/^[^:]*: //')
slow_pext=0
[ "$vendor" = AuthenticAMD ] && [ "${family:-0}" -lt 25 ] && slow_pext=1
flags=" $(grep -m 1 '^flags' /proc/cpuinfo | sed 's/^[^:]*: //') "
has() { for f in "$@"; do case $flags in *" $f "*) ;; *) return 1 ;; esac; done; }
candidates=
if [ -n "$arch" ]; then
    candidates=$arch
else
    [ $slow_pext -eq 0 ] && has avx512f avx512bw avx512vl avx512_vnni bmi2 && candidates="$candidates x86-64-vnni512"
    [ $slow_pext -eq 0 ] && has avx2 bmi2 && candidates="$candidates x86-64-bmi2"
    has avx2 && candidates="$candidates x86-64-avx2"
fi
exe=
for a in $candidates; do
    [ -x "$kit/bin/tiki-$a" ] || continue
    want=$(sed -n "s/^bench_$a=//p" "$kit/KIT.txt")
    got=$(env -u TIKI_EVALFILE "$kit/bin/tiki-$a" bench 2>/dev/null | sed -n 's/^Nodes searched *: *\([0-9]*\).*/\1/p' || true)
    if [ -n "$got" ] && { [ -z "$want" ] || [ "$got" = "$want" ]; }; then
        exe=$kit/bin/tiki-$a
        echo "Engine: tiki-$a, bench $got${want:+ (matches the kit)}"
        break
    fi
    echo "tiki-$a: bench ${got:-failed}, kit says ${want:-nothing}: skipped"
done
[ -n "$exe" ] || { echo "No kit binary runs correctly on this CPU." >&2; exit 1; }

# Trim a record cut off by the last stop (files are an 8-byte header + 68-byte records).
for f in "$dir"/uho-d*-s*.bin; do
    [ -f "$f" ] || continue
    size=$(stat -c %s "$f")
    cut=$(( (size - 8) % 68 ))
    if [ $cut -ne 0 ]; then
        truncate -s $(( size - cut )) "$f"
        echo "trimmed $cut bytes from $(basename "$f")"
    fi
done

[ -f "$dir/next-batch.txt" ] || echo 1 > "$dir/next-batch.txt"
batch=$(cat "$dir/next-batch.txt")
echo $(( batch + 1 )) > "$dir/next-batch.txt"
first=$(( seed_base + batch * 1000 + 1 ))
last=$(( seed_base + batch * 1000 + processes ))
[ $last -le 4294967295 ] || { echo "Seeds past 2^32: use a smaller --seed-base." >&2; exit 1; }

echo "$(date '+%F %T') start batch $batch: seeds $first-$last, depth $depth, $(basename "$exe"), $(grep ^commit= "$kit/KIT.txt"), $(grep ^network= "$kit/KIT.txt")" >> "$dir/datagen.log"
: > "$dir/datagen.pids"
for (( seed = first; seed <= last; seed++ )); do
    args=(datagen "$dir/uho-d$depth-s$seed.bin" "$games" "$depth" "$seed" --book "$book" --progress 100)
    [ -n "$syzygy" ] && args+=(--syzygy "$syzygy")
    env -u TIKI_EVALFILE setsid nohup nice -n 19 "$exe" "${args[@]}" > "$dir/datagen-s$seed.log" 2>&1 < /dev/null &
    echo $! >> "$dir/datagen.pids"
done
echo "Started batch $batch: $processes processes, seeds $first-$last, data in $dir. Stop with ./stop-datagen.sh."

#!/bin/bash
# Stockfish labels for every datagen position, on Linux: the twin of F:\datagen-sf\run-relabel.bat. Runs
# training/py/label_map.py relabel (Stockfish at 100k nodes, through the fitted 100k -> 1M map) from a tiki
# checkout, at low priority, detached (keeps running after logout). Resumable: stop it at any time and run
# it again; finished files are skipped. Only run it on finished datagen files: a file still being written
# is relabelled up to its size when its scoring started.
#     scripts/datagen/run-relabel.sh <datagen dir> <output dir> --map <map-100k-1m.json> --engine <stockfish>
#         [--workers <n>] [--nodes <n>]
# Afterwards, exact scores for the positions the tables hold:
#     training/syzygy_relabel/syzygy_relabel --tb <syzygy wdl dir> --rescore 1000 <output dir> <output dir>-tb
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
[ $# -ge 2 ] || { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
source=$(cd "$1" && pwd)
mkdir -p "$2"
target=$(cd "$2" && pwd)
shift 2
args=("$@")
printf '%s\n' "${args[@]}" | grep -qx -- --map || { echo "Give --map <map-100k-1m.json>" >&2; exit 2; }
printf '%s\n' "${args[@]}" | grep -qx -- --engine || { echo "Give --engine <stockfish executable>" >&2; exit 2; }
printf '%s\n' "${args[@]}" | grep -qx -- --workers || args+=(--workers "$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))")
printf '%s\n' "${args[@]}" | grep -qx -- --nodes || args+=(--nodes 100000)

echo "$(date '+%F %T') start" >> "$target/relabel.log"
cd "$root/training"
setsid nohup nice -n 19 sh -c 'python3 label_map.py relabel "$@"; echo "$(date "+%F %T") stopped" >> "$0/relabel.log"' \
    "$target" "$source" "$target" "${args[@]}" >> "$target/relabel.log" 2>&1 < /dev/null &
echo "Relabelling $source -> $target (PID $!), log $target/relabel.log"

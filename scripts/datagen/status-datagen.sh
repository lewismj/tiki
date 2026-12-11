#!/bin/bash
# Datagen progress: processes running, positions written (from the file sizes), and the last progress
# line of each running process.
#     ./status-datagen.sh [--dir <data dir>]
set -uo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
dir=$kit/data
[ "${1:-}" = --dir ] && dir=$2
running=0
if [ -f "$dir/datagen.pids" ]; then
    while read -r pid; do
        [ -n "$pid" ] && [ -d "/proc/$pid" ] && running=$((running + 1))
    done < "$dir/datagen.pids"
fi
records=0
files=0
for f in "$dir"/uho-d*-s*.bin; do
    [ -f "$f" ] || continue
    records=$(( records + ($(stat -c %s "$f") - 8) / 68 ))
    files=$((files + 1))
done
echo "Running: $running processes"
echo "Data:    $records positions in $files files ($(du -sh "$dir" 2>/dev/null | cut -f1)), $(df -h "$dir" | awk 'NR == 2 { print $4 }') free"
tail -n 3 "$dir/datagen.log" 2>/dev/null
if [ $running -gt 0 ]; then
    rate=0
    while read -r pid; do
        [ -d "/proc/$pid" ] || continue
        seed=$(tr '\0' ' ' < "/proc/$pid/cmdline" | sed -n 's/.*-s\([0-9]*\)\.bin.*/\1/p')
        line=$(tail -n 1 "$dir/datagen-s$seed.log" 2>/dev/null)
        r=$(echo "$line" | sed -n 's/.* \([0-9]*\) positions\/s.*/\1/p')
        rate=$((rate + ${r:-0}))
    done < "$dir/datagen.pids"
    echo "Rate:    ~$rate positions/s in all ($(( rate * 86400 / 1000000 ))M a day)"
fi

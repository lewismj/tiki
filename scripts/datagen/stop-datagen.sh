#!/bin/bash
# Stops the datagen processes run-datagen.sh started (the PIDs in <dir>/datagen.pids; nothing else is
# touched). The games in progress are lost; finished games are kept.
#     ./stop-datagen.sh [--dir <data dir>]
set -uo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
dir=$kit/data
[ "${1:-}" = --dir ] && dir=$2
pids=$dir/datagen.pids
[ -f "$pids" ] || { echo "No $pids: nothing started from this directory." >&2; exit 1; }
n=0
while read -r pid; do
    # Only processes that are still this kit's tiki (a PID may have been reused since).
    if [ -n "$pid" ] && grep -q "$kit/bin/tiki-" "/proc/$pid/cmdline" 2>/dev/null; then
        kill "$pid" && n=$((n + 1))
    fi
done < "$pids"
rm -f "$pids"
echo "$(date '+%F %T') stopped ($n processes)" >> "$dir/datagen.log"
echo "Stopped $n processes."

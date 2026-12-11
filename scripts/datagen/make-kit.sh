#!/bin/bash
# Builds a self-contained datagen kit for x86-64 Linux machines (e.g. a rented server), run in WSL or Linux:
#     scripts/datagen/make-kit.sh [--commit <rev>] [--net <file>] [--book <file>] [--cc <compiler>]
# The engine is built from a clean 'git archive' of <rev> (default 842061e, the build F:\datagen uses), so
# the working tree doesn't matter, with the network built in, statically linked, for three CPU levels
# (x86-64-vnni512, x86-64-bmi2, x86-64-avx2; run-datagen.sh picks one for the machine). Each is benched
# here when this machine runs it; the bench signatures go in KIT.txt and run-datagen.sh checks them on the
# target before starting.
# Writes dist/datagen-kit-<rev>-<net>.tar.gz holding datagen-kit/{bin, book, run-datagen.sh,
# stop-datagen.sh, status-datagen.sh, KIT.txt}. On the target: tar xzf it, cd datagen-kit, ./run-datagen.sh.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
commit=842061e
net=$root/models/tiki-2026-11-29.nnue
book=$root/tools/books/uho/UHO_Lichess_4852_v1.epd
cc=${CC:-clang}
arches="x86-64-vnni512 x86-64-bmi2 x86-64-avx2"

while [ $# -gt 0 ]; do
    case $1 in
        --commit) commit=$2; shift ;;
        --net) net=$(cd "$(dirname "$2")" && pwd)/$(basename "$2"); shift ;;
        --book) book=$(cd "$(dirname "$2")" && pwd)/$(basename "$2"); shift ;;
        --cc) cc=$2; shift ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
[ -f "$net" ] || { echo "No network $net" >&2; exit 1; }
[ -f "$book" ] || { echo "No book $book" >&2; exit 1; }

rev=$(git -C "$root" rev-parse --short "$commit")
netname=$(basename "$net" .nnue)
work=$(mktemp -d /tmp/datagen-kit.XXXXXX)
trap 'rm -rf "$work"' EXIT
kit=$work/datagen-kit
mkdir -p "$work/src" "$kit/bin" "$kit/book"

git -C "$root" archive "$rev" | tar -x -C "$work/src"

{
    echo "commit=$(git -C "$root" rev-parse "$rev")"
    echo "network=$(basename "$net")"
    echo "network_sha256=$(sha256sum "$net" | cut -d' ' -f1)"
    echo "book=$(basename "$book")"
    echo "built=$(date -u +%Y-%m-%dT%H:%M:%SZ) by $(basename "$0") with $($cc --version | head -n 1)"
} > "$kit/KIT.txt"

for arch in $arches; do
    echo "=== $arch"
    sh "$work/src/scripts/build-linux-wsl.sh" --static --net "$net" --arch "$arch" --cc "$cc" \
        --dir "$work/build-$arch" > "$work/build-$arch.log" 2>&1 || { tail -n 30 "$work/build-$arch.log"; exit 1; }
    exe=$kit/bin/tiki-$arch
    cp "$work/build-$arch/engine/app/tiki" "$exe"
    strip "$exe"
    if ldd "$exe" > /dev/null 2>&1; then echo "$exe isn't statically linked" >&2; exit 1; fi
    if grep -q "^TIKI_RUNS_$(echo "$arch" | tr - _):INTERNAL=1" "$work/build-$arch/CMakeCache.txt"; then
        nodes=$(env -u TIKI_EVALFILE "$exe" bench 2>&1 | sed -n 's/^Nodes searched *: *\([0-9]*\).*/\1/p')
        [ -n "$nodes" ] || { echo "bench of $arch printed no node count" >&2; exit 1; }
        echo "bench $arch: $nodes"
        echo "bench_$arch=$nodes" >> "$kit/KIT.txt"
    else
        echo "this machine doesn't run $arch: not benched"
    fi
done

cp "$book" "$kit/book/"
for f in run-datagen.sh stop-datagen.sh status-datagen.sh; do
    cp "$root/scripts/datagen/$f" "$kit/"
    sed -i 's/\r$//' "$kit/$f"
    chmod +x "$kit/$f"
done

mkdir -p "$root/dist"
out=$root/dist/datagen-kit-$rev-$netname.tar.gz
tar -C "$work" -czf "$out" datagen-kit
echo
cat "$kit/KIT.txt"
echo "Wrote $out ($(du -h "$out" | cut -f1))"

#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
target=imca@10.42.1.75
stage=/home/imca/rl-ynzz_33/jump5500-sysid-peak-stage
cli=/home/imca/rl-ynzz_33/walk-sysid-antishake4000-5dd191a-stage/build/jetson_rl
connection=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=6 "$target")

# The operator runs this during an idle window with H7 output disabled.
"${connection[@]}" bash -s -- "$stage" "$cli" <<'REMOTE'
set -euo pipefail
umask 077
test -x "$2"
mkdir -- "$1"
REMOTE
(
    cd "$root"
    sha256sum --strict -c SHA256SUMS >&2
    tar -cf - SHA256SUMS -T <(cut -c67- SHA256SUMS)
) | "${connection[@]}" "tar -xf - -C '$stage'"
"${connection[@]}" "python3 '$stage/verify_jetson.py' '$cli'"
scp -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=6 \
    "$target:$stage/export-check.json" "$root/export-check.json"

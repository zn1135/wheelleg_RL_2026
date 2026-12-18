#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
target=${1:?Supply a configured SSH alias}
stage=${2:?Supply a new absolute stage directory}
cli=${3:?Supply the absolute offline jetson_rl path}
repo=${4:?Supply the absolute board workspace containing the mjlab venv}
[[ $target =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]] || exit 2
for path in "$stage" "$cli" "$repo"; do
    [[ $path =~ ^/[[:alnum:]_./-]+$ ]] || exit 2
done
connection=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$target")
cd "$root"
sha256sum --strict -c SHA256SUMS
# Only create a fresh offline stage. Never switch the running service.
"${connection[@]}" bash -s -- "$stage" "$cli" "$repo" <<'REMOTE'
set -euo pipefail
umask 077
test -x "$2"
test -x "$3/mjlab_training/.venv/bin/python"
mkdir -- "$1"
REMOTE
tar -cf - SHA256SUMS -T <(cut -c67- SHA256SUMS) | "${connection[@]}" "tar -xf - -C '$stage'"
"${connection[@]}" "cd '$repo' && PYTHONPATH=mjlab_training/src:. PYTHONDONTWRITEBYTECODE=1 mjlab_training/.venv/bin/python '$stage/verify_jetson.py' '$cli'"

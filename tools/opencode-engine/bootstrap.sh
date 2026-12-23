#!/usr/bin/env bash
# Run inside Debian proot. Keep the existing OpenCode config and OAuth stores in place.
set -euo pipefail
rev=${1:-}
if [[ ! $rev =~ ^[a-f0-9]{40}$ ]]; then
  echo 'Supply the reviewed 40-character Vincent source commit.' >&2
  exit 2
fi
shift
umask 077
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
git -C "$stage" init -q
git -C "$stage" remote add origin https://github.com/ahmednabeelshah/vincent-ai.git
git -C "$stage" config remote.origin.promisor true
git -C "$stage" config remote.origin.partialclonefilter blob:none
git -C "$stage" fetch -q --depth=1 --filter=blob:none --no-tags origin "$rev"
test "$(git -C "$stage" rev-parse 'FETCH_HEAD^{commit}')" = "$rev"
git -C "$stage" sparse-checkout set --no-cone '/tools/opencode-engine/'
git -C "$stage" checkout -q --detach "$rev"
python3 "$stage/tools/opencode-engine/install.py" "$@"

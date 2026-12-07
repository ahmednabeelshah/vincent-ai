#!/usr/bin/env bash
set -euo pipefail

# Ubuntu 22.04's packaged Bubblewrap lacks --disable-userns.
revision=2a76602a8c71f36c1527cf9fc3417d9149822e0c
source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT

sudo apt-get update
sudo apt-get install -y meson ninja-build libcap-dev libselinux1-dev pkg-config
git -C "$source_dir" init -q
git -C "$source_dir" fetch --depth=1 https://github.com/containers/bubblewrap.git "$revision"
git -C "$source_dir" checkout -q --detach FETCH_HEAD
test "$(git -C "$source_dir" rev-parse HEAD)" = "$revision"
meson setup "$source_dir/build" "$source_dir"
meson compile -C "$source_dir/build" bwrap
sudo install -m 0755 "$source_dir/build/bwrap" /usr/bin/bwrap
/usr/bin/bwrap --version
/usr/bin/bwrap --help | grep -- --disable-userns

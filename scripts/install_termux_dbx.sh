#!/usr/bin/env bash
# Install the owner-operated Termux dbx shortcut; no authentication or jobs run.
set -eu
: "${PREFIX:?Run this installer from native Termux, not Debian}"
command -v proot-distro >/dev/null || { echo "proot-distro is required" >&2; exit 1; }
test -x "$PREFIX/bin/databricks" || { echo "Existing Databricks CLI binary required in $PREFIX/bin" >&2; exit 1; }
umask 077
cat > "$PREFIX/bin/dbx" <<'DBX'
#!/data/data/com.termux/files/usr/bin/bash
account="${1:-}"
case "$account" in
  primary|secondary) ;;
  *) echo "Usage: dbx primary|secondary COMMAND" >&2; exit 1 ;;
esac
shift
exec proot-distro login debian \
  --bind "$PREFIX/bin/databricks:/usr/local/bin/databricks" \
  -- /usr/bin/env \
  DATABRICKS_AUTH_STORAGE=plaintext \
  PATH=/usr/local/bin:/usr/bin:/bin \
  /usr/local/bin/databricks "$@" \
  --profile "vincent-$account"
DBX
chmod 700 "$PREFIX/bin/dbx"
echo "Installed dbx. Reuse existing OAuth profiles; no login or job was initiated."

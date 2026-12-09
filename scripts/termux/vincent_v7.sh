#!/usr/bin/env bash
# Vincent V7 controller (Termux). Uses the Databricks CLI profile already saved on this device; never asks for,
# reads or stores a token. Nothing starts GPU compute except `launch`, after the confirmation phrase is typed by hand.
#   scripts/termux/vincent_v7.sh doctor | sync | import | plan [K=V ...] | launch [K=V ...]
#   scripts/termux/vincent_v7.sh status RUN_ID | wait RUN_ID | result RUN_ID | cancel RUN_ID | last | summary FILE
set -euo pipefail
set +x                                   # never trace (the CLI environment must not be echoed)
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$here/v7_controller.py" "$@"

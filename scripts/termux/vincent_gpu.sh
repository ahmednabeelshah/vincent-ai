#!/usr/bin/env bash
# Vincent dual-GPU controller (Termux). Uses the Databricks CLI profile already saved on this device; never asks for,
# reads or stores a token. GPU work starts only after the authorization phrase is typed by hand (launch / go).
#   scripts/termux/vincent_gpu.sh validate [--platform auto|rtx6000|a10g] [--mode ...] [--at "YYYY-MM-DD HH:MM"]
#   scripts/termux/vincent_gpu.sh train    [--platform auto|rtx6000|a10g] [--mode ...] [--at ...] [--allow-a10g-fallback]
#   scripts/termux/vincent_gpu.sh go [--platform auto|rtx6000|a10g] [--mode conservative|optimized]
#                                    [--stage readiness|train] [--at "YYYY-MM-DD HH:MM"] [--allow-a10g-fallback]
#   scripts/termux/vincent_gpu.sh doctor | discover | plan [...] | status | wait | result | cancel | pause | recover
set -euo pipefail
set +x                                   # never trace (the CLI environment must not be echoed)
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$here/gpu_controller.py" "$@"

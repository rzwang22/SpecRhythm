#!/usr/bin/env bash
# Runs from either the repository checkout or the standalone H100 directory.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
s0="${SR_S0_DIR:-$root/build-a}"
if [[ ! -d "$s0" && -z "${SR_S0_DIR:-}" ]]; then
    s0="$root/tmp/phase-s1-audit/s0-returned/build-a"
fi
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python3}" -u -m specrhythm.serving.acceptance --s0 "$s0" "$@"

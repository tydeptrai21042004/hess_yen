#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PROFILE=smoke WORKERS="${WORKERS:-2}" bash run_all.sh "$@"

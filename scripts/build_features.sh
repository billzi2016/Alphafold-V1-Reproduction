#!/usr/bin/env bash
set -euo pipefail

python -m af1_repro.cli build-features "$@"


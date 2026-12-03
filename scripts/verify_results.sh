#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
scripts/local.sh -m scholar_title.official recompute
DEEP_PRETRAINED_SMOKE=1 scripts/local.sh -m pytest -q --junitxml=logs/final-tests.xml

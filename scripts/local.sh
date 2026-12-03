#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/cache/huggingface" TORCH_HOME="$PWD/cache/torch" MPLCONFIGDIR="$PWD/cache/matplotlib" XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/cache/tmp" TOKENIZERS_PARALLELISM=false STREAMLIT_BROWSER_GATHER_USAGE_STATS=false OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONHASHSEED=42
exec .venv/bin/python "$@"

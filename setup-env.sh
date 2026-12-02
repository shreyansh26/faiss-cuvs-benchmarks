#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

export MAMBA_ROOT_PREFIX="$PWD/.tools/mamba"
mamba=.tools/bin/micromamba
if [[ ! -x "$mamba" ]]; then
    mkdir -p .tools/bin
    archive=$(mktemp .tools/micromamba.XXXXXX)
    trap 'rm -f -- "$archive"' EXIT
    curl -fsSL --retry 2 https://micro.mamba.pm/api/micromamba/linux-64/2.10.0 -o "$archive"
    echo "9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b  $archive" | sha256sum -c -
    tar -xjf "$archive" -C .tools bin/micromamba
fi

if [[ ! -f .native/conda-meta/history ]]; then
    "$mamba" create -y -p "$PWD/.native" -f native-linux-64.lock
fi
# Verify an existing prefix before exposing its packages to uv.
diff -u <(sed -n '/^https:/p' native-linux-64.lock | sort) \
        <("$mamba" list -p "$PWD/.native" --explicit --sha256 --no-pip | sed -n '/^https:/p' | sort)

uv venv --allow-existing --python .native/bin/python --system-site-packages .venv
uv sync --locked --python .native/bin/python
uv run --locked python -c 'import faiss; assert "NVIDIA_CUVS" in faiss.get_compile_options()'

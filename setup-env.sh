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

"${CXX:-g++}" -std=c++20 -O2 -shared -fPIC -DUSE_NVIDIA_CUVS \
    -isystem .native/include/rapids -isystem .native/include \
    -isystem .native/targets/x86_64-linux/include -isystem .native/targets/x86_64-linux/include/cccl \
    cpp/rmm_pool.cpp cpp/cuvs_rabitq.cpp -L.native/lib -Wl,-rpath,'$ORIGIN' -lfaiss -lcuvs -lrmm -lcudart \
    -o .native/lib/libbenchmark_rmm_pool.so

uv venv --allow-existing --python .native/bin/python --system-site-packages .venv
uv sync --locked --python .native/bin/python
uv run --locked python -c 'import faiss; assert "NVIDIA_CUVS" in faiss.get_compile_options()'

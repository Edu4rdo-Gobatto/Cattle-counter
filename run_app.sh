#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    echo "[ERRO] Ambiente virtual .venv nao encontrado!"
    exit 1
fi

.venv/bin/python -m streamlit run app.py --server.port 8501

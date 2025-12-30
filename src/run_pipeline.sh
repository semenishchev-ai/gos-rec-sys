#!/bin/bash
set -e

PYTHON=venv/bin/python

if [ ! -f "$PYTHON" ]; then
    echo "Virtual environment not found. Please run setup first."
    exit 1
fi

echo "[1/3] Loading Data..."
$PYTHON src/data_loader.py

echo "[2/3] Generating Embeddings..."
$PYTHON src/embed.py

echo "[3/3] Building Index..."
$PYTHON src/index_builder.py

echo "Pipeline finished successfully."

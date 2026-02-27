#!/bin/bash
# Simple helper script to start the backend
set -e
cd "$(dirname "$0")"
if [ ! -d ".venv" ]; then
  python -m venv .venv
fi
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
# Run on port 8000 by default
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

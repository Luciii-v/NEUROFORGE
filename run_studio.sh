#!/bin/bash
# NEUROFORGE studio: builds the React app if needed, then serves API + UI on localhost.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
PORT="${NEUROFORGE_PORT:-8000}"
# Use $PYTHON if given, else the project's .venv, else python3. Never switch
# interpreters silently: a half-installed .venv is an error, not a fallback.
if [ -n "${PYTHON:-}" ]; then
    :
elif [ -x .venv/bin/python ]; then
    PYTHON=.venv/bin/python
else
    PYTHON=python3
    echo "[*] No .venv found; using $(command -v python3). Recommended: python3.12 -m venv .venv"
fi
if ! "$PYTHON" -c "import uvicorn, fastapi, torch, websockets, torchvision, PIL, multipart" 2>/dev/null; then
    echo "[!] $PYTHON is missing the studio dependencies. Run: $PYTHON -m pip install -r requirements.txt"
    exit 1
fi
if ! "$PYTHON" -c "import sys; sys.exit(sys.version_info[:2] < (3, 12))"; then
    echo "[!] $PYTHON is Python $("$PYTHON" -c 'import platform; print(platform.python_version())'); requirements.txt is pinned for 3.12."
fi

if lsof -ti ":$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "[!] Port $PORT is already in use (PID $(lsof -ti ":$PORT" -sTCP:LISTEN | tr '\n' ' '))."
    echo "    Stop that process or run: NEUROFORGE_PORT=8010 ./run_studio.sh"
    exit 1
fi

if [ ! -f frontend/dist/index.html ] || [ -n "$(find frontend/src -newer frontend/dist/index.html -print -quit)" ]; then
    echo "[*] Building the studio frontend..."
    (cd frontend && { [ -d node_modules ] || npm install; } && npm run build)
fi

echo "[*] NEUROFORGE studio on http://127.0.0.1:$PORT"
exec "$PYTHON" -m uvicorn server:app --host 127.0.0.1 --port "$PORT"

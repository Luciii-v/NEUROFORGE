#!/bin/bash
cd "$(dirname "$0")"
( sleep 6; open "http://127.0.0.1:${NEUROFORGE_PORT:-8000}" ) &
./run_studio.sh

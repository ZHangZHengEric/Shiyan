#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"
app="$here/build/拾言实验室.app"
resources="$app/Contents/Resources"
mkdir -p "$app/Contents/MacOS" "$resources" "$here/build/module-cache"
if [[ ! -x .venv/bin/python ]]; then
    "${PYTHON:-python3}" -m venv .venv
fi
if ! .venv/bin/python -c 'import torch, transformers; assert transformers.__version__ == "4.57.6"' 2>/dev/null; then
    .venv/bin/python -m pip install 'torch>=2.6' 'transformers==4.57.6'
fi
if [[ $# -gt 0 ]]; then
    model="$(cd "$1" && pwd)"
    test -f "$model/config.json"
    printf '%s' "$model" > "$resources/initial-model.txt"
fi
printf '%s' "$here/.venv/bin/python" > "$resources/python.txt"
export MACOSX_DEPLOYMENT_TARGET=14.0
xcrun swiftc -swift-version 5 -O -module-cache-path "$here/build/module-cache" \
    Sources/*.swift -o "$app/Contents/MacOS/ShiyanLab"
cp Info.plist "$app/Contents/"
cp runtime/worker.py ShiyanLab.icns "$resources/"
mkdir -p "$resources/shiyan"
cp ../model/shiyan/{__init__.py,agent.py,tokenizer.py,chat.py,sft_protocol.py,agent_chat_template.jinja} "$resources/shiyan/"
codesign --force --sign - "$app"
printf '%s\n' "$app"

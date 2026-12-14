#!/usr/bin/env bash
# Builds Zero-DCE_code.zip, the file the Colab notebooks unzip from Drive.
# Layout inside the zip: Zero-DCE_code/{model.py,nimbus.py,Myloss.py,dataloader.py,lowlight_*.py,snapshots/,dark2pc/}
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -r Zero-DCE_code "$tmp/Zero-DCE_code"
cp -r dark2pc "$tmp/Zero-DCE_code/dark2pc"
find "$tmp" -name __pycache__ -type d -exec rm -rf {} +
rm -f Zero-DCE_code.zip
(cd "$tmp" && zip -qr "$OLDPWD/Zero-DCE_code.zip" Zero-DCE_code)
echo "wrote Zero-DCE_code.zip"

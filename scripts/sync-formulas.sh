#!/bin/sh
# Copy ocr-formulas' catalogue into ocrkit's built-in snapshot.
#   scripts/sync-formulas.sh ../ocr-formulas
set -eu
src=${1:?usage: sync-formulas.sh <ocr-formulas checkout>}
dst=$(dirname "$0")/../models/catalogue
rm -rf "$dst/formulas" "$dst/verification"
mkdir -p "$dst/formulas" "$dst/verification"
cp "$src"/formulas/*.json "$dst/formulas/"
cp "$src/verification/ocrkit.json" "$dst/verification/"
git -C "$src" rev-parse HEAD > "$dst/SOURCE"
if [ -n "$(git -C "$src" status --porcelain -- formulas verification)" ]; then
  echo "dirty" >> "$dst/SOURCE"
fi
echo "synced $(head -1 "$dst/SOURCE")"

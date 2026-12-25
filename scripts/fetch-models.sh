#!/bin/sh
# 公開モデルを取得し、SHA-256 を確かめて、引数のフォルダ(既定はこのリポジトリの models/)に置く
set -eu
to=${1:-$(dirname "$0")/../models}
mkdir -p "$to"

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d ' ' -f 1; }

fetch() { # ファイル名 SHA-256
  if [ ! -f "$to/$1" ] || [ "$(sha256 "$to/$1")" != "$2" ]; then
    curl -fL --retry 3 -sS -o "$to/$1.part" "https://huggingface.co/alfredplpl/Meguru-30M-onnx/resolve/ec7527d3a19937965fff8f9046faa4cfd6053c2b/$1"
    [ "$(sha256 "$to/$1.part")" = "$2" ] || { echo "$1 の SHA-256 が違います" >&2; exit 1; }
    mv "$to/$1.part" "$to/$1"
  fi
  echo "$1"
}

fetch model.int8.onnx 6f6b4225b25808be6853ebf06eb0c47add7bba045a2df5ac05bba80a6818c193
fetch tokenizer.json df690edf37fdf0e26e161b2c745e3e13f7caec33796a10436b162b3a7f56152a

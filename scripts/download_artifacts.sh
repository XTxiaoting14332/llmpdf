#!/usr/bin/env bash
set -euo pipefail

repo="${GITHUB_REPO:-XTxiaoting14332/llmpdf}"
tag="${RELEASE_TAG:-v0.1.1}"
base="https://github.com/${repo}/releases/download/${tag}"

cd "$(dirname "$0")/.."
mkdir -p dist

for file in llmpdf.pdf tinygpt27_final.tgq; do
  echo "downloading ${file} from ${base}"
  curl -fL --retry 3 --connect-timeout 20 -o "dist/${file}" "${base}/${file}"
done

sha256sum -c dist/sha256sums.txt

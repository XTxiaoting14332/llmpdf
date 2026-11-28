#!/usr/bin/env bash
set -euo pipefail

repo="${GITHUB_REPO:-XTxiaoting14332/llmpdf}"
tag="${RELEASE_TAG:-v0.2.0}"
url="https://github.com/${repo}/releases/download/${tag}/llmpdf.pdf"

mkdir -p public/dist
cp index.html public/index.html

echo "downloading release PDF: ${url}"
curl -fL --retry 3 --connect-timeout 20 -o public/dist/llmpdf.pdf "${url}"

expected="$(awk '$2 == "dist/llmpdf.pdf" { print $1 }' dist/sha256sums.txt)"
actual="$(sha256sum public/dist/llmpdf.pdf | awk '{ print $1 }')"
if [ -z "${expected}" ] || [ "${actual}" != "${expected}" ]; then
  echo "SHA256 mismatch for downloaded llmpdf.pdf" >&2
  echo "expected: ${expected:-missing}" >&2
  echo "actual:   ${actual}" >&2
  exit 1
fi

echo "vercel static output ready in public/"

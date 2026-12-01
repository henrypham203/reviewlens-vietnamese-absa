#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
gh auth status
if [[ ! -d .git ]]; then
  git init -b main
  git add .
  git commit -m "Release ReviewLens Vietnamese smartphone ABSA"
fi
if git remote get-url origin >/dev/null 2>&1; then
  echo "Thư mục đã có origin. Dừng để tránh push nhầm repo." >&2
  exit 1
fi
git diff --quiet && git diff --cached --quiet || { echo "Commit thay đổi trước khi push."; exit 1; }
gh repo create "${1:-reviewlens-vietnamese-absa}" --private --source=. --remote=origin --push

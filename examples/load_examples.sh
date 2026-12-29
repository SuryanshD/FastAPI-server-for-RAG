#!/usr/bin/env bash
# Ingest the sample documents into a running server, then run one query.
# Usage: ./examples/load_examples.sh [base_url]   (default http://127.0.0.1:8000)
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8000}"
cd "$(dirname "$0")"

for f in cats.txt rockets.txt sourdough.txt; do
  echo "Ingesting $f"
  curl -sS --fail-with-body -X POST "$BASE_URL/ingest" -F "file=@$f"
  echo
done

echo "Query: how fast does a spacecraft need to go to stay in orbit?"
curl -sS --fail-with-body -X POST "$BASE_URL/query" \
  -H 'Content-Type: application/json' \
  -d '{"query": "how fast does a spacecraft need to go to stay in orbit?", "top_k": 2}'
echo

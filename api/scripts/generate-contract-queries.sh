#!/usr/bin/env bash
# Regenerate tests/contract/queries/<product>/ from each product's schema.
set -euo pipefail

cd "$(dirname "$0")/.."
schema=$(mktemp)
trap 'rm -f "$schema"' EXIT
for product in "${@:-platform ppp}"; do
    for p in $product; do
        cargo run --quiet --locked --example export-schema --features "product-$p" > "$schema"
        rm -rf "tests/contract/queries/$p"
        uv run --quiet tests/contract/generate_queries.py "$schema" "tests/contract/queries/$p"
    done
done

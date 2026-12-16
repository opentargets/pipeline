# /// script
# requires-python = ">=3.13"
# dependencies = ["graphql-core==3.3.2"]
# ///
"""Check a product's GraphQL schema against the change register.

    uv run scripts/check-graphql-changes.py <product> <schema.graphql>

Every breaking or dangerous change from docs/graphql/baseline/<product>.graphql (the schema at the
import from platform-api-nextgen) must have a row in docs/graphql_changes.csv, and every row must
still be a change. A row is `product,change,consumer_action,pr`: `change` is graphql-core's
sentence for it, verbatim. New changes are printed as rows to fill in.
"""

import csv
import sys
from pathlib import Path

from graphql import build_schema
from graphql.utilities import find_breaking_changes, find_dangerous_changes

API = Path(__file__).resolve().parent.parent
REGISTER = API / 'docs' / 'graphql_changes.csv'
COLUMNS = ['product', 'change', 'consumer_action', 'pr']
PRODUCTS = ('platform', 'ppp')


def changes(product: str, schema: Path) -> set[str]:
    old = build_schema((API / 'docs' / 'graphql' / 'baseline' / f'{product}.graphql').read_text())
    new = build_schema(schema.read_text())
    return {c.description for c in [*find_breaking_changes(old, new), *find_dangerous_changes(old, new)]}


def registered(product: str) -> dict[str, dict[str, str]]:
    with REGISTER.open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            sys.exit(f'{REGISTER}: columns must be {",".join(COLUMNS)}')
        rows = list(reader)
    if extra := [r['change'] for r in rows if None in r]:
        sys.exit(f'{REGISTER}: rows with more than {len(COLUMNS)} fields (quote commas): {extra}')
    if empty := [r['change'] for r in rows if not all((r[c] or '').strip() for c in COLUMNS)]:
        sys.exit(f'{REGISTER}: rows with an empty field: {empty}')
    if unknown := [r['change'] for r in rows if r['product'] not in PRODUCTS]:
        sys.exit(f'{REGISTER}: rows whose product is not one of {",".join(PRODUCTS)}: {unknown}')
    keys = [(r['product'], r['change']) for r in rows]
    if duplicates := sorted({k for k in keys if keys.count(k) > 1}):
        sys.exit(f'{REGISTER}: duplicate rows: {duplicates}')
    return {r['change']: r for r in rows if r['product'] == product}


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in PRODUCTS:
        sys.exit(__doc__)
    product, schema = sys.argv[1], Path(sys.argv[2])
    found, rows = changes(product, schema), registered(product)
    unregistered, stale = sorted(found - rows.keys()), sorted(rows.keys() - found)
    if unregistered:
        print(f'{len(unregistered)} {product} changes with no row in {REGISTER.relative_to(API)}; add, filled in:')
        writer = csv.writer(sys.stdout, lineterminator='\n')
        for change in unregistered:
            writer.writerow([product, change, '<what a consumer must change>', '<PR>'])
    if stale:
        print(f'{len(stale)} {product} rows that are no longer a change; remove them:')
        for change in stale:
            print(f'  {change}')
    if unregistered or stale:
        sys.exit(1)
    print(f'{product}: {len(found)} breaking or dangerous changes since the import, all registered')


if __name__ == '__main__':
    main()

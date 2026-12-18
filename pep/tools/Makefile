# The targets CI runs when a PR changes pep-tools, as for every member.
.PHONY: dev test lint

dev:  ## Install pep-tools with every dependency group
	uv sync --locked --all-groups

test:  ## Run the tests and doctests
	uv run --frozen pytest -rxs

lint:  ## Lint and type-check
	uv run --frozen ruff check . && uv run --frozen ty check

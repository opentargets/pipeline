include ../common.mk

# `make test MEMBER=spark` runs pps-spark (sources/spark); no MEMBER runs core.
# Each member gets its own environment holding exactly its closure (`--exact` removes
# anything an ad-hoc uv command installed there, e.g. into the default `pps/.venv`).
MEMBER  ?=
MEMBERS := $(notdir $(patsubst %/,%,$(dir $(wildcard sources/*/pyproject.toml))))
DIR     := $(if $(MEMBER),sources/$(MEMBER),.)
PACKAGE := $(if $(MEMBER),pps-$(MEMBER),pps)
# `make build MEMBER=<name>` tags a member's dev version, `pps-<name>@v<version>...`
PKG     := $(PACKAGE)
MARKERS ?=
UV_RUN  := UV_PROJECT_ENVIRONMENT='$(CURDIR)/$(DIR)/.venv' uv run --frozen --exact --all-groups --package $(PACKAGE) --directory $(DIR)

.PHONY: sync lint test schema schema-check sync-all lint-all test-all
sync: ## Install a member's closure and its groups into its environment
	@UV_PROJECT_ENVIRONMENT='$(CURDIR)/$(DIR)/.venv' uv sync --frozen --exact --all-groups --package $(PACKAGE)

lint: ## Lint a member (MEMBER=<name>, unset for core) in its environment
	@$(UV_RUN) ruff check src tests && $(UV_RUN) ty check

test: ## Test a member (MEMBER=<name>, unset for core) in its environment, spark and network tiers included
	@$(UV_RUN) pytest -rxs -m '$(MARKERS)'

schema: ## Write a member's settings schema, sources/<MEMBER>/steps.schema.json, in its environment
	@$(UV_RUN) pps schema --package $(PACKAGE)

schema-check: ## Fail if a member's committed settings schema is missing or stale
	@$(UV_RUN) pps schema --package $(PACKAGE) --check

sync-all lint-all test-all: %-all:
	@$(MAKE) --no-print-directory $*
	@for m in $(MEMBERS); do $(MAKE) --no-print-directory $* MEMBER=$$m || exit 1; done

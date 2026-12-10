# `make dev PEP=ukb_ppp` works on pep/pipelines/ukb_ppp; without PEP, on pep-tools and every pep.
# Each is its own uv project, with its own lock and its own .venv.
PEP  ?=
PEPS := $(notdir $(patsubst %/,%,$(dir $(wildcard pipelines/*/pyproject.toml))))
DIRS := $(if $(PEP),pipelines/$(PEP),tools $(addprefix pipelines/,$(PEPS)))

.PHONY: dev test lint
dev: ## Install a pep (PEP=<name>), or pep-tools and every pep, with all dependency groups
	@for d in $(DIRS); do (cd $$d && uv sync --frozen --all-groups) || exit 1; done

test: ## Test a pep (PEP=<name>), or pep-tools and every pep
	@for d in $(DIRS); do (cd $$d && uv run --frozen pytest -q) || exit 1; done

lint: ## Lint and type-check a pep (PEP=<name>), or pep-tools and every pep
	@for d in $(DIRS); do (cd $$d && uv run --frozen ruff check . && uv run --frozen ty check) || exit 1; done

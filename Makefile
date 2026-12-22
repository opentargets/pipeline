### HOUSEKEEPING TARGETS ###
COMPONENTS := pis pts orchestration pos datamodels
# api joins the aggregate targets only where cargo is installed; make <target>-api always runs it
RUST_COMPONENTS := $(if $(shell command -v cargo 2>/dev/null),api)
# rustfmt.toml needs nightly options; matches RUST_NIGHTLY in check.yaml
RUST_NIGHTLY := nightly-2026-09-21

.PHONY: help clean test dev versions


#: HOUSEKEEPING TARGETS ############################################################################
help:
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "\033[36m%-9s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

clean-%:
	@rm -rf $*/.venv $*/coverage.xml $*/.coverage $*/.pytest_cache $*/.ruff_cache
	@echo "cleaned $*"

clean-api:
	@cd api && cargo clean
	@echo "cleaned api"

clean: $(addprefix clean-,$(COMPONENTS) $(RUST_COMPONENTS))  ## Remove build/test artifacts from all components
	@rm -rf .git/hooks/pre-commit
	@echo "cleaned all components"
####################################################################################################


#: TEST TARGETS ####################################################################################
lint-%: %/pyproject.toml
	@cd $* && uv run --frozen ruff check . && uv run --frozen ty check
	@echo "lint completed for $*"

lint-api:
	@cd api && cargo +$(RUST_NIGHTLY) fmt --all --check && cargo clippy --locked --all-targets --features product-platform,shape-check -- -D warnings \
		&& cargo clippy --locked --all-targets --features product-ppp,shape-check -- -D warnings
	@echo "lint completed for api"

lint: versions $(addprefix lint-,$(COMPONENTS) $(RUST_COMPONENTS))  ## Run linter for all components
	@echo "lint completed for all components"

versions:  ## Check ruff, ty and uv are pinned to one version everywhere, and polars across pts, pos and datamodels
	@./scripts/check_tool_versions.py

test-%: dev-%
	@cd $* && uv run --frozen pytest -rxs
	@echo "tests completed for $*"

CONTRACT_DIR := $(CURDIR)/api/target/contract
CONTRACT_ROWS ?= 30

contract-api:  ## Run api's contract tests on pos's test bed: needs ClickHouse :8123 and OpenSearch :9200
	@mkdir -p $(CONTRACT_DIR)
	@for p in platform ppp; do \
		(cd pos && uv run --frozen pos-ddl --create --product $$p --rows $(CONTRACT_ROWS)) > $(CONTRACT_DIR)/$$p.sql \
		&& (cd pos && uv run --frozen pos-ddl --indices --product $$p) > $(CONTRACT_DIR)/$$p.json \
		&& (cd api && API_CONTRACT_REQUIRE=1 API_CONTRACT_SQL=$(CONTRACT_DIR)/$$p.sql \
			API_CONTRACT_INDICES=$(CONTRACT_DIR)/$$p.json cargo test --locked --features product-$$p,shape-check --test contract) \
		|| exit 1; \
	done
	@echo "contract tests completed for api"

test-api: dev-api
	@cd api && cargo test --locked --features product-platform && cargo test --locked --features product-ppp
	@echo "tests completed for api"

test: $(addprefix test-,$(COMPONENTS) $(RUST_COMPONENTS))  ## Run tests for all components
	@echo "tests completed for all components"
####################################################################################################


#: DEVELOPMENT TARGETS #############################################################################
.git/hooks/pre-commit:
	@uv tool install prek
	@uvx prek install
	@echo prek hook installed

dev-%: %/pyproject.toml .git/hooks/pre-commit
	@cd $* && uv sync --frozen --all-groups --all-extras
	@echo "dev dependencies installed for $*"

dev-api: .git/hooks/pre-commit
	@rustup toolchain install $(RUST_NIGHTLY) --profile minimal --component rustfmt
	@cd api && cargo fetch --locked
	@echo "dev dependencies installed for api"

dev: $(addprefix dev-,$(COMPONENTS) $(RUST_COMPONENTS))  ## Install dev dependencies for all components
	@echo "dev dependencies installed for all components"
####################################################################################################

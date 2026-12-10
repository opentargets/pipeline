### HOUSEKEEPING TARGETS ###
COMPONENTS := pis pps pts orchestration pos datamodels pep

.PHONY: help clean test test-scripts dev versions


#: HOUSEKEEPING TARGETS ############################################################################
help:
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "\033[36m%-9s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

clean-%:
	@rm -rf $*/.venv $*/coverage.xml $*/.coverage $*/.pytest_cache $*/.ruff_cache
	@echo "cleaned $*"

clean-pps:
	@rm -rf pps/.venv pps/sources/*/.venv pps/.pytest_cache pps/sources/*/.pytest_cache pps/.ruff_cache
	@echo "cleaned pps"

clean-pep:
	@rm -rf pep/tools/.venv pep/pipelines/*/.venv pep/tools/.pytest_cache pep/pipelines/*/.pytest_cache \
		pep/tools/.ruff_cache pep/pipelines/*/.ruff_cache
	@echo "cleaned pep"

clean: $(addprefix clean-,$(COMPONENTS))  ## Remove build/test artifacts from all components
	@rm -rf .git/hooks/pre-commit
	@echo "cleaned all components"
####################################################################################################


#: TEST TARGETS ####################################################################################
lint-%: %/pyproject.toml
	@cd $* && uv run --frozen ruff check . && uv run --frozen ty check
	@echo "lint completed for $*"

# pps is a uv workspace: each member is linted and tested in its own environment (pps/makefile)
lint-pps:
	@$(MAKE) --no-print-directory -C pps lint-all
	@echo "lint completed for pps"

# pep: pep-tools and each pep are linted and tested in their own environment (pep/makefile)
lint-pep:
	@$(MAKE) --no-print-directory -C pep lint
	@echo "lint completed for pep"

lint: versions $(addprefix lint-,$(COMPONENTS))  ## Run linter for all components
	@echo "lint completed for all components"

versions:  ## Check ruff, ty and uv are pinned to one version everywhere
	@./scripts/check_tool_versions.py

test-%: dev-%
	@cd $* && uv run --frozen pytest -rxs
	@echo "tests completed for $*"

test-pps: dev-pps
	@$(MAKE) --no-print-directory -C pps test-all
	@echo "tests completed for pps"

test-pep: dev-pep
	@$(MAKE) --no-print-directory -C pep test
	@echo "tests completed for pep"

# the release scripts, on a throwaway git repository
test-scripts:  ## Run the release script tests
	@uv run --no-project --with pytest==9.0.3 --with packaging==26.2 pytest scripts/tests -rxs
	@echo "tests completed for scripts"

test: $(addprefix test-,$(COMPONENTS)) test-scripts  ## Run tests for all components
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

dev-pps: pps/pyproject.toml .git/hooks/pre-commit
	@$(MAKE) --no-print-directory -C pps sync-all
	@echo "dev dependencies installed for pps"

dev-pep: pep/tools/pyproject.toml .git/hooks/pre-commit
	@$(MAKE) --no-print-directory -C pep dev
	@echo "dev dependencies installed for pep"

dev: $(addprefix dev-,$(COMPONENTS))  ## Install dev dependencies for all components
	@echo "dev dependencies installed for all components"
####################################################################################################

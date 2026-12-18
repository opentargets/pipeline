### HOUSEKEEPING TARGETS ###
COMPONENTS := pis pts orchestration pos datamodels pep

.PHONY: help clean test test-scripts dev versions pep-e2e pep-e2e-clean


#: HOUSEKEEPING TARGETS ############################################################################
help:
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "\033[36m%-9s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

clean-%:
	@rm -rf $*/.venv $*/coverage.xml $*/.coverage $*/.pytest_cache $*/.ruff_cache
	@echo "cleaned $*"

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

# pep: pep-tools only; CI tests each member on its own, and make -C pep walks them all
lint-pep:
	@$(MAKE) --no-print-directory -C pep/tools lint
	@echo "lint completed for pep-tools"

lint: versions $(addprefix lint-,$(COMPONENTS))  ## Run linter for all components
	@echo "lint completed for all components"

versions:  ## Check ruff, ty and uv are pinned to one version everywhere, and polars across pts, pos and datamodels
	@./scripts/check_tool_versions.py

test-%: dev-%
	@cd $* && uv run --frozen pytest -rxs
	@echo "tests completed for $*"

test-pep: dev-pep
	@$(MAKE) --no-print-directory -C pep/tools test
	@echo "tests completed for pep-tools"

# the release scripts, on a throwaway git repository
test-scripts:  ## Run the release script tests
	@uv run --no-project --with pytest==9.0.3 --with packaging==26.2 pytest scripts/tests -rxs
	@echo "tests completed for scripts"

# the pep process end to end on a throwaway member, with act (scripts/pep_e2e.py)
pep-e2e:  ## Walk a throwaway pep through the pep process (KEEP=1 keeps it)
	@GITHUB_TOKEN=$$(gh auth token 2>/dev/null) uv run --no-project --python 3.13 scripts/pep_e2e.py $(if $(KEEP),--keep)

pep-e2e-clean:  ## Remove the repositories a failed pep-e2e kept
	@uv run --no-project --python 3.13 scripts/pep_e2e.py --clean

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

dev-pep: pep/tools/pyproject.toml .git/hooks/pre-commit
	@$(MAKE) --no-print-directory -C pep/tools dev
	@echo "dev dependencies installed for pep-tools"

dev: $(addprefix dev-,$(COMPONENTS))  ## Install dev dependencies for all components
	@echo "dev dependencies installed for all components"
####################################################################################################

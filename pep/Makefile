# `make dev MEMBER=ukb_ppp` runs the target in pep/pipelines/ukb_ppp; without MEMBER, in pep-tools
# and every member with a Makefile. Each target is the one CI runs (see a member's Makefile).
MEMBER ?=
MEMBERS := $(notdir $(patsubst %/,%,$(dir $(wildcard pipelines/*/Makefile))))
DIRS := $(if $(MEMBER),pipelines/$(MEMBER),tools $(addprefix pipelines/,$(MEMBERS)))

.PHONY: dev test lint
dev: ## Install a member (MEMBER=<name>), or pep-tools and every member
	@for d in $(DIRS); do $(MAKE) --no-print-directory -C $$d dev || exit 1; done

test: ## Test a member (MEMBER=<name>), or pep-tools and every member
	@for d in $(DIRS); do $(MAKE) --no-print-directory -C $$d test || exit 1; done

lint: ## Lint and type-check a member (MEMBER=<name>), or pep-tools and every member
	@for d in $(DIRS); do $(MAKE) --no-print-directory -C $$d lint || exit 1; done

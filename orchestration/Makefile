.DEFAULT_GOAL := cloud-dev
LOCAL_DEV_CREDENTIALS ?= ~/.config/gcloud/application_default_credentials.json

### HOUSEKEEPING TARGETS ###
.PHONY: help clean clean-vm \
        test lint check local-airflow cloud-airflow tunnel \
				upload-eqtl-catalogue-readme upload-ukb-ppp-readme \
				upload-finngen-gwas-readme upload-finngen-multiome-readme \
				upload-finngen-meta-three-way-readme \
				upload-gwas-catalog-buckets-readme upload-gwas-catalog-genetic-correlation-readme \
				upload-gnomad-bucket-readme upload-intervals-bucket-readme \
				upload-decode-readme upload-decode-smp-finemapping-readme upload-eqtlgen-readme upload-eqtlgen-ingestion-readme upload-sle-map-readme upload-otar2065-microglia-readme upload-aida-readme

help: ## Show the help message
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "\033[36m%-36s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

include ../common.mk

clean: ## Clean the project
	@AIRFLOW__API__SECRET_KEY=$$(openssl rand -hex 32) \
	AIRFLOW__API_AUTH__JWT_SECRET=$$(openssl rand -hex 32) \
	AIRFLOW__API_AUTH__JWT_ISSUER=$${AIRFLOW__API_AUTH__JWT_ISSUER:-airflow} \
	docker compose down --remove-orphans && \
	rm -rf logs dist .venv .pytest_cache .ruff_cache deployment/.terraform deployment/plan.out

clean-vm: ## Destroy the Airflow development VM
	@echo "Destroying Airflow development VM..."
	@terraform -chdir=./deployment init -reconfigure > /dev/null 2>&1 || (echo "Failed to initialize Terraform" && exit 1)
	@VM_OUTPUT=$$(terraform -chdir=./deployment output -raw up_airflow_dev_vm 2>&1); \
	if echo "$$VM_OUTPUT" | grep -q "up-airflow-dev-"; then \
		echo "Found VM: $$VM_OUTPUT"; \
		echo "Destroying VM..."; \
		terraform -chdir=./deployment destroy -auto-approve; \
	else \
		echo "No VM found or already destroyed."; \
	fi

### DEVELOPMENT TARGETS ###
sync:
	@uv sync --frozen --all-groups --all-extras

test: sync ## Run unit tests
	@uv run --frozen pytest -rxs

lint: sync ## Lint codebase
	@uv run --frozen ruff check . && uv run --frozen ty check

check: lint test ## run all checks

# compose autoloads .env; it is git-ignored so that the airflow secrets the cloud VM
# generates into it can never be committed. seed it from the tracked example.
.env:
	@cp .env.example .env

local-airflow: .env  ## Start a local AirFlow instance used for development
	@AIRFLOW__API__SECRET_KEY=$$(openssl rand -hex 32) \
	AIRFLOW__API_AUTH__JWT_SECRET=$$(openssl rand -hex 32) \
	AIRFLOW__API_AUTH__JWT_ISSUER=$${AIRFLOW__API_AUTH__JWT_ISSUER:-airflow} \
	GOOGLE_APPLICATION_CREDENTIALS=$(LOCAL_DEV_CREDENTIALS) docker compose -f compose.yaml -f compose.local.yaml up -d --build --remove-orphans

cloud-airflow: ## Start a remote AirFlow instance used for running the unified pipeline
	@./deployment/start.sh

tunnel: ## Tunnel to the remote AirFlow instance
	@./deployment/tunnel.sh


### OTHER TARGETS ###

build-dag-svgs: ## Generate visual representations of Airflow DAGs for documentation purposes
	@uv sync --frozen --all-groups
	@AIRFLOW__CORE__DAGS_FOLDER=src/orchestration/dags uv run --frozen airflow db migrate
	@AIRFLOW__CORE__DAGS_FOLDER=src/orchestration/dags uv run --frozen airflow dags reserialize
	@$(foreach dag, \
		datasources/gwas_catalog_data/gwas_catalog_sumstats_pics/gwas_catalog_sumstats_pics \
		datasources/gwas_catalog_data/gwas_catalog_sumstats_susie_clumping \
		datasources/gwas_catalog_data/gwas_catalog_sumstats_susie_finemapping \
		datasources/gwas_catalog_data/gwas_catalog_top_hits/gwas_catalog_top_hits \
		datasources/gwas_catalog_data/gwas_catalog_heritability_estimate \
		datasources/gwas_catalog_data/gwas_catalog_genetic_correlation/gwas_catalog_genetic_correlation \
		datasources/gnomad_data/gnomad_ingestion \
		datasources/ukb_ppp_eur_data/ukb_ppp_eur_finemapping \
		datasources/ukb_ppp_eur_data/ukb_ppp_eur_harmonisation \
		datasources/finngen_data/meta/three-way/finngen_ukb_mvp_meta \
		datasources/finngen_data/finngen_gwas/finngen_gwas_ingestion \
		datasources/finngen_data/finngen_multiome/finngen_multiome_ingestion \
		datasources/eqtl_catalogue_data/eqtl_catalogue_ingestion \
		datasources/eqtl_catalogue_data/otar2065_microglia/otar2065_microglia_ingestion \
		datasources/eqtl_catalogue_data/aida/aida_ingestion \
		datasources/decode_data/decode_ingestion \
		datasources/decode_data/decode_smp_finemapping/decode_smp_finemapping \
		datasources/eqtlgen_data/eqtlgen_ingestion/eqtlgen_ingestion \
		datasources/sle_map_data/sle_map_ingestion \
		credible_set_qc/credible_set_qc \
		unified_pipeline/unified_pipeline, \
		AIRFLOW__CORE__LOAD_EXAMPLES=false AIRFLOW__CORE__DAGS_FOLDER=src/orchestration/dags uv run --frozen airflow dags show --save docs/$(dag).svg $(notdir $(dag));)

upload-eqtl-catalogue-readme: ## Upload the eqtl_catalogue_data readme to a run folder: make upload-eqtl-catalogue-readme BUCKET=gs://eqtl_catalogue_data/r8/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-eqtl-catalogue-readme BUCKET=gs://eqtl_catalogue_data/r8/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage rsync docs/datasources/eqtl_catalogue_data $(BUCKET)/docs

upload-ukb-ppp-readme: ## Upload the ukb_ppp_eur README.md to a run folder: make upload-ukb-ppp-readme BUCKET=gs://ukb_ppp_eur_data/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-ukb-ppp-readme BUCKET=gs://ukb_ppp_eur_data/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage cp docs/datasources/ukb_ppp_eur_data/README.md $(BUCKET)/docs/README.md

upload-finngen-gwas-readme: ## Upload the finngen gwas readme to a run folder: make upload-finngen-gwas-readme BUCKET=gs://finngen_data/gwas/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-finngen-gwas-readme BUCKET=gs://finngen_data/gwas/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage rsync docs/datasources/finngen_data/finngen_gwas $(BUCKET)/docs

upload-finngen-multiome-readme: ## Upload the finngen multiome readme to a run folder: make upload-finngen-multiome-readme BUCKET=gs://finngen_data/multiome/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-finngen-multiome-readme BUCKET=gs://finngen_data/multiome/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage rsync docs/datasources/finngen_data/finngen_multiome $(BUCKET)/docs

upload-finngen-meta-three-way-readme: ## Upload the finngen three-way meta-analysis readme to a run folder: make upload-finngen-meta-three-way-readme BUCKET=gs://finngen_data/meta/three-way/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-finngen-meta-three-way-readme BUCKET=gs://finngen_data/meta/three-way/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage rsync docs/datasources/finngen_data/meta/three-way $(BUCKET)/docs

upload-gwas-catalog-buckets-readme: ## Upload gwas_catalog readme to the bucket(s)
	@gcloud storage rsync docs/datasources/gwas_catalog_data gs://gwas_catalog_inputs/docs
	@gcloud storage rsync docs/datasources/gwas_catalog_data gs://gwas_catalog_sumstats_susie/docs
	@gcloud storage rsync docs/credible_set_qc gs://gwas_catalog_sumstats_susie/docs/credible_set_qc

upload-gwas-catalog-top-hits-readme: ## Upload the gwas_catalog_top_hits readme to a run folder: make upload-gwas-catalog-top-hits-readme BUCKET=gs://gwas_catalog_top_hits/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-gwas-catalog-top-hits-readme BUCKET=gs://gwas_catalog_top_hits/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage rsync docs/datasources/gwas_catalog_data/gwas_catalog_top_hits $(BUCKET)/docs

upload-gwas-catalog-sumstats-pics-readme: ## Upload the gwas_catalog_sumstats_pics readme to a run folder: make upload-gwas-catalog-sumstats-pics-readme BUCKET=gs://gwas_catalog_sumstats_pics/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-gwas-catalog-sumstats-pics-readme BUCKET=gs://gwas_catalog_sumstats_pics/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage rsync docs/datasources/gwas_catalog_data/gwas_catalog_sumstats_pics $(BUCKET)/docs

upload-gwas-catalog-genetic-correlation-readme: ## Upload the gwas_catalog_genetic_correlation readme to a run folder: make upload-gwas-catalog-genetic-correlation-readme BUCKET=gs://gwas_catalog_genetic_correlation/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-gwas-catalog-genetic-correlation-readme BUCKET=gs://gwas_catalog_genetic_correlation/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage rsync docs/datasources/gwas_catalog_data/gwas_catalog_genetic_correlation $(BUCKET)/docs

upload-gnomad-bucket-readme: ## Upload gnomad_data readme to the bucket
	@gcloud storage rsync docs/datasources/gnomad_data gs://gnomad_data_2/docs

upload-intervals-bucket-readme: ## Upload intervals readme to the bucket
	@gcloud storage rsync docs/datasources/interval_data gs://interval_data/docs

upload-eqtlgen-ingestion-readme: ## Upload the eqtlgen ingestion readme to a run folder: make upload-eqtlgen-ingestion-readme BUCKET=gs://eqtlgen_data/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-eqtlgen-ingestion-readme BUCKET=gs://eqtlgen_data/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage rsync docs/datasources/eqtlgen_data/eqtlgen_ingestion $(BUCKET)/docs

upload-sle-map-readme: ## Upload the sle_map_data readme to a run folder: make upload-sle-map-readme BUCKET=gs://sle_map_data/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-sle-map-readme BUCKET=gs://sle_map_data/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage rsync docs/datasources/sle_map_data $(BUCKET)/docs

upload-otar2065-microglia-readme: ## Upload the OTAR2065 microglia readme to a run folder: make upload-otar2065-microglia-readme BUCKET=gs://eqtl_catalogue_data/otar2065_microglia/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-otar2065-microglia-readme BUCKET=gs://eqtl_catalogue_data/otar2065_microglia/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage rsync docs/datasources/eqtl_catalogue_data/otar2065_microglia $(BUCKET)/docs

upload-aida-readme: ## Upload the AIDA readme to a run folder: make upload-aida-readme BUCKET=gs://eqtl_catalogue_data/aida/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-aida-readme BUCKET=gs://eqtl_catalogue_data/aida/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage rsync docs/datasources/eqtl_catalogue_data/aida $(BUCKET)/docs

upload-eqtlgen-readme: ## Upload the eqtlgen_data readme to a run folder: make upload-eqtlgen-readme BUCKET=gs://eqtlgen_data/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-eqtlgen-readme BUCKET=gs://eqtlgen_data/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage cp docs/datasources/eqtlgen_data/README.md $(BUCKET)/docs/README.md

upload-decode-smp-finemapping-readme: ## Upload the decode smp fine-mapping readme to a run folder: make upload-decode-smp-finemapping-readme BUCKET=gs://decode_data/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-decode-smp-finemapping-readme BUCKET=gs://decode_data/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage rsync docs/datasources/decode_data/decode_smp_finemapping $(BUCKET)/docs

upload-decode-readme: ## Upload the decode_data readme to a run folder: make upload-decode-readme BUCKET=gs://decode_data/prod/<YYYYMMDDTHHMMSS>
	$(if $(BUCKET),,$(error BUCKET is not set: make upload-decode-readme BUCKET=gs://decode_data/prod/<YYYYMMDDTHHMMSS>))
	@gcloud storage cp docs/datasources/decode_data/README.md docs/datasources/decode_data/decode_ingestion.svg $(BUCKET)/docs/

update-bucket-docs: ## Upload all datasource readmes to their buckets
update-bucket-docs: upload-gwas-catalog-buckets-readme \
										upload-gnomad-bucket-readme upload-intervals-bucket-readme

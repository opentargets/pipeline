#!/usr/bin/env bash
# Dataproc init action of the pep smoke_dataproc: installs the pep, at the git ref in the
# cluster metadata key PEP_REF (a full commit SHA or a release tag), into the Python that
# PySpark jobs run under. pyspark and py4j come from the image's Spark.
set -euxo pipefail

readonly REPO_URI=https://github.com/opentargets/pipeline
readonly FOLDER=pep/pipelines/smoke_dataproc
readonly UV_VERSION=0.13.13

function retry() {
    for attempt in 1 2 3 4 5; do
        "$@" && return 0
        sleep $((attempt * 10))
    done
    return 1
}

ref=$(/usr/share/google/get_metadata_value attributes/PEP_REF)
# shellcheck disable=SC1091
set +u && source /etc/profile.d/effective-python.sh && set -u
python=${PYSPARK_PYTHON}
retry "${python}" -m pip install "uv==${UV_VERSION}"

# a GitHub HTTP/2 defect fails some unauthenticated fetches
git config --system http.version HTTP/1.1
src=$(mktemp -d)
git -C "${src}" init -q
git -C "${src}" remote add origin "${REPO_URI}.git"
git -C "${src}" sparse-checkout set "${FOLDER}"
retry git -C "${src}" fetch -q --depth 1 --filter=blob:none origin "${ref}"
retry git -C "${src}" checkout -q FETCH_HEAD

"${python}" -m uv export --quiet --project "${src}/${FOLDER}" --frozen --no-dev --no-editable \
    --format pylock.toml --no-emit-package pyspark --no-emit-package py4j --output-file "${src}/pylock.toml"
retry "${python}" -m uv pip install --python "${python}" --no-break-system-packages \
    --preview-features pylock -r "${src}/pylock.toml"
"${python}" -c 'import pep_smoke_dataproc, pyspark; print("pep_smoke_dataproc on pyspark", pyspark.__version__)'

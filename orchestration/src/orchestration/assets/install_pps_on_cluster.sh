#!/usr/bin/env bash
# Dataproc init action of the clusters of the pps steps: installs a pps workspace member
# at a release tag into the Python the PySpark jobs run under.
#
# Metadata keys:
#   PPS_PACKAGE_REF  the git tag of the member, url-encoded (e.g. pps-smoke-spark%40v2026.12.10)
#   PPS_MEMBER       the uv workspace member to install (e.g. pps-smoke-spark)

set -euo pipefail

set -x

readonly REPO_URI="https://github.com/opentargets/pipeline"
readonly UV_VERSION="0.13.13"
readonly METADATA_URI="http://metadata.google.internal/computeMetadata/v1/instance/attributes"
readonly WORKSPACE="pps"

function err() {
    echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')]: $*" >&2
    exit 1
}

function run_with_retry() {
    local -r cmd=("$@")
    local delay=5
    for ((i = 0; i < 5; i++)); do
        if "${cmd[@]}"; then
            return 0
        fi
        sleep "${delay}"
        delay=$((delay * 2))
    done
    err "Failed to run command: ${cmd[*]}"
}

# Print the value of a metadata key, nothing when it is not set (404).
# Any other failure, after retries, ends the script.
function metadata() {
    local -r key="$1"
    local body code
    body=$(mktemp)
    code=$(curl -s --retry 5 --retry-connrefused -o "${body}" -w '%{http_code}' \
        -H 'Metadata-Flavor: Google' "${METADATA_URI}/${key}") || true
    case "${code}" in
        200) cat "${body}" ;;
        404) ;;
        *) rm -f "${body}"; err "reading metadata key ${key} failed: HTTP status ${code:-none}" ;;
    esac
    rm -f "${body}"
}

# Read the required keys PPS_PACKAGE_REF and PPS_MEMBER.
function resolve_package() {
    PPS_PACKAGE_REF=$(metadata PPS_PACKAGE_REF)
    readonly PPS_PACKAGE_REF
    if [[ -z "${PPS_PACKAGE_REF}" ]]; then
        err "must specify the PPS_PACKAGE_REF metadata key"
    fi
    PPS_MEMBER=$(metadata PPS_MEMBER)
    readonly PPS_MEMBER
    if [[ -z "${PPS_MEMBER}" ]]; then
        err "must specify the PPS_MEMBER metadata key"
    fi
}

# The interpreter PySpark jobs run under. Dataproc exports it as PYSPARK_PYTHON
# from /etc/profile.d/effective-python.sh, on the 2.x (conda) and 3.0 (Pixi) images.
# https://cloud.google.com/dataproc/docs/tutorials/python-configuration
function spark_python() {
    set +u
    # shellcheck disable=SC1091
    source /etc/profile.d/effective-python.sh
    set -u
    if [[ -z "${PYSPARK_PYTHON:-}" || ! -x "${PYSPARK_PYTHON}" ]]; then
        err "PYSPARK_PYTHON is not set to an executable by /etc/profile.d/effective-python.sh"
    fi
    echo "${PYSPARK_PYTHON}"
}

function main() {
    local cluster_name
    cluster_name=$(/usr/share/google/get_metadata_value attributes/dataproc-cluster-name)
    echo "export DATAPROC_CLUSTER_NAME=${cluster_name}" >> /etc/profile.d/custom_env_vars.sh

    resolve_package
    local python
    python=$(spark_python)
    "${python}" --version

    # uv goes into the same environment, then installs into it explicitly with --python
    if ! "${python}" -m pip --version; then
        "${python}" -m ensurepip
    fi
    run_with_retry "${python}" -m pip install "uv==${UV_VERSION}"

    # Temporary: a GitHub HTTP/2 defect makes unauthenticated fetches fail on
    # some git builds -- the ref advertisement returns 200, the pack negotiation
    # 401. Covers the fetch below. Remove once GitHub resolves it.
    # https://github.com/orgs/community/discussions/206581
    git config --system http.version HTTP/1.1

    local ref src
    ref=$(printf '%b' "${PPS_PACKAGE_REF//%/\\x}")
    src=$(mktemp -d)
    git -C "${src}" init -q
    git -C "${src}" remote add origin "${REPO_URI}.git"
    git -C "${src}" sparse-checkout set "${WORKSPACE}"
    run_with_retry git -C "${src}" fetch -q --depth 1 --filter=blob:none origin "${ref}"
    # blob:none fetches file contents lazily, during checkout
    run_with_retry git -C "${src}" checkout -q FETCH_HEAD
    git -C "${src}" log -1 --format="${PPS_MEMBER} source: %H %s"

    # the export lists the member and the workspace members it depends on as folders
    # of the checkout, so one install covers them. pyspark and py4j come from the
    # image's Spark
    "${python}" -m uv export --quiet --project "${src}/${WORKSPACE}" --package "${PPS_MEMBER}" \
        --frozen --no-dev --no-editable \
        --format pylock.toml --no-emit-package pyspark --no-emit-package py4j \
        --output-file "${src}/pylock.toml"
    echo "Install package..."
    run_with_retry "${python}" -m uv pip install --python "${python}" --no-break-system-packages \
        --preview-features pylock -r "${src}/pylock.toml"
    # report only: packages the image ships may declare pins the lock does not meet
    "${python}" -m uv pip check --python "${python}" || true
    "${python}" -c 'import pyspark; print("pyspark", pyspark.__version__, pyspark.__file__)'
}

# sourced by the tests, which call the functions themselves
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main
fi

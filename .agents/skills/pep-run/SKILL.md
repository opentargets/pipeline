---
name: pep-run
description: Build or test-run a pep member (a pipeline in pep/pipelines/<member>/): its command line, its runner (Dataproc install script or Dockerfile for Batch or a VM), its staging DAG and a run on test, stubbed or on the cloud.
---

# Building and test-running a pep member

This skill is guidance: how a member is built is the agent's choice, within the contract
of `pep/AGENTS.md`. `pep scaffold <member> --runs-on dataproc|batch|vm`, repeated for
each runner the member needs, starts from working code: a command line that writes a
small dataset, its test, the install script or Dockerfile, and a DAG with one step per
runner. Replace the example steps with the member's own.

## The command line

The templates run the member as `python -m pep_<member> <engine> --output <path>`, with
every input and output path an argument, so one DAG step is one command and a test can
call it on local paths. Any command line the DAG can call works.

## Where a step runs

- **Dataproc.** `install.sh` is the cluster's init action: it installs the member, at the
  ref in the cluster metadata key `PEP_REF`, into the Python PySpark jobs run under
  (`PYSPARK_PYTHON`), with pyspark and py4j from the image. The job's `main` is a file of
  the member. `setup` copies both from
  `https://raw.githubusercontent.com/opentargets/pipeline/{{pep_ref}}/pep/pipelines/<member>/…`
  into the run's `bin/`. Use a Dataproc 3.0 image (Spark 4.1, Python 3.12).
- **Batch or a VM.** The member's `Dockerfile` installs it with `uv sync --frozen --no-dev`;
  the member folder is the build context. `setup` builds the image before the steps and
  skips the build when Artifact Registry holds it:

  ```yaml
  setup:
    - build:
        ref: '{{pep_ref}}'
        folder: pep/pipelines/<member>
        image: '{{image}}'
  ```

  The step names the same `{{image}}`. A Batch runnable runs `/bin/bash` with its
  `inline_commands`; a VM step runs its `command` as the container's command.

## Refs and images

- `pep_ref` is the member's latest release tag in the test and prod phases (found with
  `git tag --list 'pep-<kebab>@v*'`), and any pushed commit by its full 40-character SHA
  before them. Quote a SHA in YAML: an all-digit SHA reads as a number.
- `image` is `europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-<kebab>:<tag>`.
  A Docker tag holds no `@`: use the date version of a release, or the short SHA of a
  commit. A tag is built once, so new code needs a new tag.
- The build is a Cloud Build task, deferred while it runs, and runs once: a failed build
  is a failed run, rerun after the fix.

## Useful loops

- `make -C pep/pipelines/<member> dev test lint`: what CI runs.
- The stubbed DAG run, with no cloud: `cd orchestration && STUBBED_DAG_FOLDER=<dag folder>
  STUBBED_DAG_ENV=test uv run --frozen pytest -q tests/test_stubbed_run.py`. Every task must
  succeed, the image built must be the image run, the build must fetch the ref, and every
  output must sit under the run's `output`. The DAG folder's `.airflowignore` must be gone.
- A run on the test environment, as the `staging-dag-run` skill describes: a new, empty
  `output` folder, every task `success`, and no cluster or VM left afterwards.

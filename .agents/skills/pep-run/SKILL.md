---
name: pep-run
description: Build or test-run a pep (a pipeline in pep/pipelines/<name>/): wire its staging DAG on Dataproc, Batch or a VM (install script or Dockerfile, setup copies and image builds), push a commit and run the DAG on test.
---

# Building and test-running a pep

A pep's DAG is an ordinary staging DAG whose steps run the pep's own commands.
`pep scaffold <name> --runs-on dataproc|batch|vm`, repeated for each runner the pep
needs, starts it from working code: a command line that writes a small dataset, its
test, the install script or Dockerfile, and the DAG's setup and one step per runner.
Replace the example steps with the pep's own. The process around this work (approval
PRs, the status file) is in `pep/AGENTS.md`.

## Core

1. [entry] A pep runs as `python -m pep_<name>`, with every input and output path an argument.
2. [runners] A step runs on Dataproc (an install script and a job file, copied by setup), on Batch or on a VM (the pep's Dockerfile, built by setup); `pep scaffold <name> --runs-on <runner>` writes each.
3. [refs] `pep_ref` is a full commit SHA on test and a release tag on prod, quoted in YAML.
4. [images] An image tag is the short SHA on test and the date version on prod, and each tag is built once.
5. [test-run] A test run writes to a new, empty output folder and leaves no cluster or VM.

## Steps

1. **Write the pep's command line.** A `__main__.py` in `src/pep_<name>/` runs one unit of
   work, `python -m pep_<name> <args>`, and takes every input and output path as an
   argument. Done when `make -C pep test lint PEP=<name>` passes.
2. **Ship how it runs**, per step kind (see *Where a step runs*): an `install.sh` and a job
   file for Dataproc, a `Dockerfile` in the pep folder for Batch or a VM. Done when every
   DAG step has its kind and the files it needs.
3. **Fill in the DAG's `config.yaml`**: each environment's `output`, `pep_ref` and, for an
   image, `image`; the `setup` copies or build; the steps. Delete the DAG folder's
   `.airflowignore`. Done when the orchestration tests pass
   (`cd orchestration && uv run --frozen pytest -q tests/test_dag_validation.py`) and
   `prek run yamlfmt --files <config.yaml>` passes.
4. **Push and run on test.** Push the branch, set the test `pep_ref` to the pushed commit
   (full SHA, quoted) and the test `output` to a new, empty folder, then run the DAG as the
   `staging-dag-run` skill describes. Done when every task ended `success`, the output
   exists, and no cluster or VM of the run is left.

## Where a step runs

- **Dataproc.** `install.sh` is the cluster's init action: it installs the pep, at the ref
  in the cluster metadata key `PEP_REF`, into the Python PySpark jobs run under
  (`PYSPARK_PYTHON`), with pyspark and py4j from the image. The job's `main` is the pep's
  `__main__.py`. `setup` copies both from
  `https://raw.githubusercontent.com/opentargets/pipeline/{{pep_ref}}/pep/pipelines/<name>/…`
  into the run's `bin/`. Use a Dataproc 3.0 image (Spark 4.1, Python 3.12).
- **Batch or a VM.** The pep's `Dockerfile` installs it with `uv sync --frozen --no-dev`;
  the pep folder is the build context. `setup` builds the image before the steps and
  skips the build when Artifact Registry holds it:

  ```yaml
  setup:
    - build:
        ref: '{{pep_ref}}'
        folder: pep/pipelines/<name>
        image: '{{image}}'
  ```

  The step names the same `{{image}}`. A Batch runnable runs `/bin/bash` with its
  `inline_commands`, e.g. `[-c, 'python -m pep_<name> --output {{output}}/output']`; a VM
  step runs its `command` as the container's command.

## Refs and images

- `pep_ref` is a full 40-character commit SHA on test and a release tag
  (`pep-<kebab-name>@v<date>`) on prod. Quote a SHA in YAML: an all-digit SHA reads as a
  number.
- `image` is `europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-<kebab-name>:<tag>`.
  A Docker tag holds no `@`, so the tag is the short SHA on test and the date version on
  prod. A tag is built once: a new commit needs a new tag.
- The build is a Cloud Build task, deferred while it runs, and runs once: a failed build
  is a failed run, rerun after the fix.

# AI-use disclosure

**Scope:** the `CMRI_model` deployment tree in this repository, v0.1.0-rc1 and
the v0.1.0-rc2 integration repair (`docs/14_RC2_INTEGRATION_REPAIR.md`).

## What AI assistance was used for

Parts of this repository were produced with AI assistance (Anthropic Claude,
via Claude Code) working under the direction of the CMRI researcher, who
specified the scientific configuration, reviewed the output and authorised the
publication of this repository.

AI assistance covered:

* implementation of the source-weighted sampler, the lipid-sources continual
  pretraining task and the two arm launchers;
* the Slurm-aware checkout resolver and the heart_v2 resource-guard
  integration;
* the HPC verification tool and its ten checks;
* the preflight, readiness, holdout and audit tooling;
* the local test suites;
* the v0.1.0-rc2 integration repair: reproducing the HPC failures against the
  pinned Uni-Core, the epoch/cache/tolerance-horizon fixes and their
  regression tests; and
* the documentation under `docs/` and this repository's `CHANGELOG.md`.

AI assistance was **not** used to generate scientific data, experimental
labels, molecular structures or measured results. No result in this repository
was produced by a language model.

## What the scientific configuration rests on

The scientific design — the LUMI-lab three-stage framework, the reference data
weights, the 5% LNPDB intervention, the training hyperparameters and the
General checkpoint to initialise from — was specified by the researcher and is
recorded in `docs/04_CONTINUAL_ARMS_DESIGN.md`. The General replay fraction is
**derived** from measured dataset record counts rather than chosen; see §2 of
that document.

## Verification status at v0.1.0-rc1 (unchanged at rc2)

**HPC runtime verification is pending.** The following are implemented and
locally tested but **not** verified against the cluster:

* the General and virtual Ugi record counts the replay fraction is derived
  from (~38.33% is the historical expectation, not a measurement);
* every GPU-dependent check, including the batch-448 fp16 production-scale
  step and its peak-memory figure;
* the real Uni-Core batch-iterator composition tests: at rc2 they execute and
  pass on a CPU workstation against the pinned Uni-Core (`ace6fae`), but have
  not yet been re-run in `heart_gpu` on the HPC;
* the reserved experimental holdout, which is **UNRESOLVED** because the
  reserved identity list is unavailable.

`docs/00_STATUS.md` draws the distinction between implemented code and measured
results for every task. `docs/06_TEST_REPORT.md` separates local passes,
unexecuted tests, missing-dependency errors and pre-existing failures.

## Why this file exists rather than a commit trailer

AI involvement was previously recorded as a `Co-Authored-By` trailer on the
initial commit. At the repository owner's request the commit metadata now
carries the institutional identity alone, and the disclosure lives here
instead: it applies to the whole delivery rather than to one commit, and it is
discoverable without reading git history.

This file must be kept current if AI assistance is used for later changes, and
must not be removed to conceal AI involvement.

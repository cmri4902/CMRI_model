# CMRI_model

Molecular pretraining and lipid continual-pretraining for the CMRI heart/liver
project.

> **Status: reviewed implementation, not yet executed on the HPC.**
> No training job was submitted, no GPU ran, and nothing was pushed to any
> remote. Every result in this tree is either a verified fact read out of the
> input archives, or a local synthetic test. See `docs/06_TEST_REPORT.md`.

---

## The three models

| Display name | Initialisation | Continual data | Run name |
|---|---|---|---|
| `CMRI_model-General` | — | — (existing H200 checkpoint, 1,000,000 updates) | `heart-h200-b448-v1` *(historical, unchanged)* |
| `CMRI_model-Ugi` | the General checkpoint | **100%** virtual Ugi library | `CMRI_model-continual-ugi` |
| `CMRI_model-Ugi-LNPDB` | the same checkpoint | **95%** virtual Ugi + **5%** LNPDB | `CMRI_model-continual-ugi-lnpdb` |

The 5% is a fraction of **molecule presentations per contrastive group** — 22
or 23 of every 448 — not a per-epoch data weight. Both arms use **no general
replay** and a **matched** training configuration; the LNPDB fraction is the
only intended difference.

**The scientific question:** does adding LNPDB improve on the virtual library
alone, at a fixed training budget? No answer is claimed here; this delivery
prepares the experiment.

## Layout

```
CMRI_model/
├── heart-molecular-pretraining/   model source, training scripts, model tests
├── validation/                    evaluation scripts, tests, notebooks, evidence
├── config/cmri_model_paths.yaml   HPC path contract (env-overridable)
├── tools/                         repo, naming and checkpoint audits
├── docs/                          reports and instructions (below)
└── reports/local_test_run/        raw output of the local test run
```

The two siblings mirror the HPC deployment
`/home/ypan/heart_liver/model_train/CMRI_model/`, so a clone reproduces it.

## Start here

| Document | |
|---|---|
| `docs/00_STATUS.md` | **implementation vs results** — what is done, what needs the HPC |
| `docs/12_HPC_VERIFICATION.md` | **the nine HPC checks** — run this first on the cluster |
| `docs/08_HPC_EXECUTION.md` | **exact commands** — deploy, verify, evaluate, submit |
| `docs/03_TASK1_H200_GENERAL_AUDIT.md` | audit of the General pretraining and the contrastive objective |
| `docs/04_CONTINUAL_ARMS_DESIGN.md` | the two arms, the 5% design, matched configuration |
| `docs/06_TEST_REPORT.md` | what was tested, what was not, what could not be |
| `docs/01_RECONCILIATION_REPORT.md` | input reconciliation, verified facts, pre-existing issues |
| `docs/02_CHANGED_FILES.md` | every added and modified file |
| `docs/05_TASK6_AB_REPAIR.md` | root cause and fix of `KeyError: 'unimol_contrastive_pilot'` |
| `docs/07_LNPDB_READINESS.md` | LNPDB gates — **arm B is blocked until these pass** |
| `docs/09_LUMI_LAB_COMPARISON.md` | protocol for a future LUMI-lab comparison |
| `docs/10_DEPLOYMENT_AND_GIT.md` | authorization, repository hygiene, publication |
| `docs/11_FIGURE_PANEL_MAPPING.md` | old-to-new Figure 1 panel mapping |
| `docs/CMRI_MODEL_NAMING_AUDIT.md` | what was renamed, what must never be |

## Quick checks (safe, read-only)

On the HPC, start with the nine checks:

```bash
cd heart-molecular-pretraining/model/pretrain
bash scripts/verify_cmri_model_hpc.sh --login         # checks 1, 3, 4, 5, 6, 8
bash scripts/verify_cmri_model_hpc.sh --print-submit  # show the sbatch command
bash scripts/verify_cmri_model_hpc.sh --submit        # all nine, on cmri-gpu05
```

GPU jobs default to **`cmri-gpu05`** (the H200 CUDA diagnostic passed there and
failed on `cmri-gpu04`). Override with `CMRI_GPU_NODELIST` or
`CMRI_GPU_EXCLUDE` — one or the other, never both.

Anywhere:

```bash
python tools/cmri_model_paths.py --check          # HPC path contract
python tools/verify_checkpoint_compatibility.py   # the rename did not break the checkpoint
python tools/naming_audit.py --strict             # naming consistency
python tools/repo_audit.py --strict               # size + restricted artifacts
python tools/explain_baseline_mismatch.py         # why the integrity test fails
cd heart-molecular-pretraining/model/pretrain \n  && python tools/check_experimental_holdout.py --verify-arm-a-eval
cd validation && python -m pytest tests -q --continue-on-collection-errors
cd heart-molecular-pretraining/model/pretrain && python -m pytest tests -q --continue-on-collection-errors
```

Latest local run: **382 passed, 1 failed, 10 skipped, 76 environment errors.**
The one failure is the pre-existing integrity-baseline mismatch, diagnosed in
`docs/13_INTEGRITY_BASELINE.md` and deliberately left failing. Every error is
a dependency absent on Windows; they resolve in `heart_gpu`. Eight further
tests (the real batch-iterator module) are written but **have not executed
anywhere** — see `docs/06_TEST_REPORT.md` §4a. Numbers and caveats:
`docs/06_TEST_REPORT.md`.

AI-use disclosure for this delivery: [`AI_USE.md`](AI_USE.md).

## The two production arms

Both follow the LUMI-lab three-stage framework and **replay General data**:

| Source | `CMRI_model-Ugi` | `CMRI_model-Ugi-LNPDB` |
|---|---:|---:|
| General | `p_general` (~38.33%) | `p_general` (~38.33%) |
| virtual Ugi | `1 - p_general` | `0.95 - p_general` |
| LNPDB | 0% | 5% |

Fractions are of **all** molecular presentations. `p_general` is derived from
LUMI-lab's reference data weights (General 0.5, Virtual 1.0) and the measured
training-eligible record counts — never hardcoded, and recomputed if the
library changes:

```bash
cd heart-molecular-pretraining/model/pretrain
python tools/check_source_sampler.py --derive-replay \
  --general-data <general lmdb dir> --lipid-splits <virtual splits.json>
```

The 5% LNPDB is taken from the virtual share, so General exposure is identical
in both arms — group by group. `docs/04_CONTINUAL_ARMS_DESIGN.md` §2.

## Running the arms — check-only by default

```bash
cd heart-molecular-pretraining/model/pretrain
bash scripts/continual_virtual_only.sh                     # arm A: plan + pre-flights
CMRI_LNPDB_SPLITS=.../splits.json \
  bash scripts/continual_virtual_lnpdb.sh                  # arm B
bash scripts/continual_virtual_only.sh --compare           # matched-config diff
```

Submission requires **both** `--submit` and `CMRI_CONFIRM_SUBMIT=1`. Neither
script calls `sbatch` on its own.

## Things that must not change

* the H200 checkpoint path, filename and run name — it is **not** retrained
  because the project was renamed, and is **never** copied into this repository
* Uni-Core task/model/arch/loss registry ids, Python package and class names
* historical pilot run names and labels
* the protected general-pretraining scripts (the CMRI_model-named entry points
  are wrappers in front of them)
* the `heart_gpu` environment name and the `HEART_*` environment contract

See `docs/CMRI_MODEL_NAMING_AUDIT.md` for the full list and the reasons.

## Licences

`model/unimol/` contains code derived from **Uni-Mol** (MIT, DP Technology)
and **LUMI-lab** (GPL-3.0, commit `611e02b`). Notices and per-file headers are
preserved in `model/unimol/LICENSE.Uni-Mol`,
`model/unimol/LICENSE.LUMI-lab` and `model/unimol/THIRD_PARTY_NOTICES.md`.
**Confirm licence compatibility before publishing** (`docs/10_...` §6).

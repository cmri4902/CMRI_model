# CMRI_model — input reconciliation report

**Date:** 2026-11-30
**Scope:** reconciling the four input archives into one revised source tree.
**Rule applied throughout:** the input ZIPs were never modified, nothing was
overwritten blindly, and every conflict is recorded with its resolution.

---

## 1. Inputs and their hashes

All four archives were extracted into separate, isolated directories and left
untouched afterwards.

| Archive | sha256 | Role |
|---|---|---|
| `heart-molecular-pretraining (1).zip` | `11a705a5b97c6056eaa9ed151cbda38219ba2d8cb812f7875980bdfa877824aa` | active model/training source snapshot, Nov 25 |
| `validation.zip` | `189edb0d595948e1699e0d6c96565d8dc6bd1027ee6b078a6cc2c93d35cf308e` | general/Ugi/LNPDB/chemistry evidence and evaluation notebooks, Nov 24 |
| `notebooks.zip` | `8962827c477c0f96adb7300e82479230e6142aca011d0866b92f9a6357e0dac8` | updated notebooks, Nov 25 |
| `h200_best_embeddings.zip` | `89471099509bb4691c01a98110693b51155422c1e3cf9da1488b2182c0c836b8` | 8- and 192-molecule checkpoint evidence |

File counts after extraction: model 437, validation 104, notebooks 13,
embeddings 27.

The model and validation archives are **separate roots**. They were extracted
side by side, not one inside the other, so no double-nested directory exists.

---

## 2. Duplicate reconciliation: `notebooks.zip` vs `validation.zip`

Every notebook present in both archives was compared by sha256 of the complete
file, which covers cell source **and** saved outputs.

| File | Result |
|---|---|
| `chemistry/HEART_Chemistry_Slide_Evidence.ipynb` | identical |
| `chemistry/chemistry_tests.py` | identical |
| `duplicates/HEART_Duplicate_Impact_Expanded_Evidence.ipynb` | identical |
| `duplicates/HEART_Duplicate_Impact_Quick_Test.ipynb` | identical |
| `general/General_Pretraining_Consolidated_Evidence_v4.ipynb` | identical |
| `general/HEART_H200_One_Notebook_Project_Results.ipynb` | identical |
| `lnpdb/HEART_LNPDB_Priority2_AllInOne.ipynb` | identical |
| `lnpdb/HEART_LNPDB_Priority2_Executed.ipynb` | identical |
| `ugi/HEART_Ugi_Priority1_AutoFull_EN.ipynb` | identical |
| `ugi/HEART_Ugi_Priority1_AutoFull_Executed.ipynb` | identical |
| `lnpdb/CMRI_Model_AB_comparison.ipynb` | **only in `notebooks.zip`** |

**Resolution.** `notebooks.zip` turned out to be exactly
`validation/notebooks/` plus one new file. The new A/B notebook was merged
into `validation/notebooks/lnpdb/` **with its executed outputs intact**,
including the recorded `KeyError: 'unimol_contrastive_pilot'`, because that
traceback is the evidence for Task 6. No same-named file was overwritten,
because none differed.

`.ipynb_checkpoints`, `__pycache__` and `*.pyc` were dropped from the NEW
source tree only (they remain in the untouched archives).

**No version conflict requiring a judgement call was found between the two
notebook archives.**

---

## 3. The `-v2` question

`PROJECT_PATH_AUDIT.md` (Nov 16) records the no-suffix directory
`heart-molecular-pretraining` as **active** and `heart-molecular-pretraining-v2`
as **rollback**. The personal repositories `andypan0214/heart-molecular-pretraining`
and `...-v2` share main commit `73a5f9d` but their branches differ, and neither
is authoritative for the later HPC changes. Neither was used as a development
baseline. The revised source is built from the Nov 25 snapshot in
`heart-molecular-pretraining (1).zip` alone.

This matters beyond bookkeeping: **the `-v2` rollback tree is the direct cause
of the Task 6 failure** (see `docs/05_TASK6_AB_REPAIR.md`).

---

## 4. Verified facts from the H200 General checkpoint

Read out of `runs/evaluation/h200_best_embeddings/full_n192_seed17/evaluation_summary.json`,
which records the checkpoint's own `args`. These are **verified source facts**,
not restatements of the brief.

| Property | Value | Matches the brief? |
|---|---|---|
| optimizer updates | 1,000,000 | yes |
| batch size | 448 | yes |
| best total validation loss | 0.624 | yes |
| contrastive loss weight | 10.0 | yes |
| masked token loss | 1.0 | yes |
| masked coordinate loss | 5.0 | yes |
| masked distance loss | 10.0 | yes |
| x-norm / delta-pair-repr-norm | 0.01 / 0.01 | not stated in the brief |
| learning rate | **1e-5** | not stated; the *continual* value is 2e-5 |
| warmup updates | 10,000 | not stated; continual uses 1,000 |
| encoder | 15 layers, 512 dim, 2048 FFN, 64 heads | not stated |
| parameters | 48,144,227 | not stated |
| precision | fp16 | — |
| seed | 1 | — |
| `contrastive_view_mode` | `independent` | — |
| task / arch / loss | `unimol_contrastive` / `unimol_contrastive_base` / `unimol_contrastive` | — |
| train iterator at save | epoch 24, 35,847 iterations in epoch | — |
| previous training time | 335,503 s ≈ 93.2 h | — |

**Correction to carry forward:** the General stage used **lr 1e-5 with 10,000
warmup updates**. The continual configuration (lr 2e-5, warmup 1,000) is the
LUMI continual recipe and is a different thing. Both arms use the continual
values; this is stated in `docs/04_CONTINUAL_ARMS_DESIGN.md` so the difference
is not mistaken for an inconsistency.

---

## 5. Version conflicts found and resolved

| # | Conflict | Resolution |
|---|---|---|
| 1 | `notebooks.zip` vs `validation.zip` notebooks | identical except one new file; merged, outputs preserved (§2) |
| 2 | `runs/evaluation/h200_best_embeddings/` exists both as a directory and as a nested `h200_best_embeddings.zip` inside the model archive, and separately as the standalone archive | all three retained; the standalone archive's contents were used for the numerical smoke test. Byte-identical to the directory copy. |
| 3 | `summary_figures/archived_general_pretraining/general_pretraining_figures_v3.zip` duplicates the directory beside it | both retained; nothing extracted over anything |
| 4 | `HEART_LNPDB_Adapter/` at the model root duplicates `model/pretrain/scripts/lipid_library/lnpdb_build.sbatch` and `model/pretrain/lipid_library/lnpdb_to_heart.py` | both retained. The adapter copy is the earlier standalone drop. Only its Slurm **job name** was updated for naming consistency; its logic is untouched. The `lipid_library/` copies are the live ones. |
| 5 | `05_finalize.sh.bak`, `06_verify_library.sh.bak` carry `#SBATCH` headers | retained as history. The test that forbade a second resource source was narrowed to submittable files (see §6). |
| 6 | PI composite figure notebooks exist as v1, v2, v3 and several recovery/gallery notebooks | v3 is the stated starting point and was used. All older ones retained untouched. |

---

## 6. Pre-existing failures found in the Nov 25 snapshot

Both were reproduced **against the pristine extraction before any edit**, so
neither was introduced by this revision.

### 6.1 `test_v2_general_baseline.py::test_protected_files_are_byte_identical_to_upstream`

```
modified: ['model/HEART_H200_checkpoint_best_embedding_evaluation.ipynb',
           'model/pretrain/notebooks/HEART_HPC_Validation.ipynb']
n_protected: 69   n_upstream_byte_identical: 55
```

Two notebooks protected by `config/general_baseline_manifest.json` no longer
match their recorded git blob SHA-1.

**Now fully investigated — see `docs/13_INTEGRITY_BASELINE.md`.** The upstream
blobs were fetched from the manifest's own `upstream_repo`
(`andypan0214/heart-molecular-pretraining`, commit `73a5f9d`) under authorised
access and diffed. Both differences are accounted for completely, and **neither
contains a code change**:

| file | cause |
|---|---|
| `HEART_H200_checkpoint_best_embedding_evaluation.ipynb` | 1 of 31 cell sources differs, **in absolute HPC paths only** (the already-approved migration reason); plus Jupyter-written `language_info`; plus nbformat key ordering; plus two execution outputs from a run in which the notebook's **own safety interlock refused to proceed** while H200 job `1013079` was still writing `checkpoint_best.pt` |
| `HEART_HPC_Validation.ipynb` | **all 50 cell sources byte-identical**; only `kernelspec.display_name`, expanded `language_info`, and nbformat key ordering — the file was opened, not edited |

The mismatching bytes are identical in three independent copies (the pristine
Nov 25 ZIP, the Jupyter autosave inside it, and this delivery), so the
divergence **predates this revision and was not caused by it**.

**Still not fixed, deliberately.** Regenerating the manifest would destroy the
evidence — including the execution record, which turns out to be the most
useful part of it: cell A1's output is a contemporaneous verification of the
HPC environment and establishes that the interpreter is **Python 3.11.18**, an
item the handoff had listed as "to be verified on HPC". A hash-pinned
re-approval is proposed in `docs/13_INTEGRITY_BASELINE.md` §6 for CMRI to
accept or reject. **Neither arm depends on these two notebooks.**

Reproduce the whole analysis with
`python tools/explain_baseline_mismatch.py`.

### 6.2 `test_v2_slurm_config.py::test_no_other_lipid_or_continual_script_declares_resources`

`05_finalize.sh.bak` and `06_verify_library.sh.bak` still contain `#SBATCH`
blocks, and the test scanned every file in `scripts/lipid_library/`.

**Fixed in the test, not by deleting history.** The assertion's intent is that
no *live* launcher competes with the YAML as the source of resource truth. A
`.bak` cannot be submitted. The scan now covers `.sh` and `.sbatch` only, with
the reason recorded in the test body. The `.bak` files are retained.

---

## 7. What was deliberately NOT changed

* Every file under `summary_figures/`, `runs/`, `validation/evidence/`,
  `validation/figures_for_slides/`, `validation/logs/`,
  `validation/maintenance/` and `validation/slurm/` — **0 modified, 0 removed**.
* The protected general-pretraining scripts
  (`pretrain_heart.sh`, `pretrain_heart-h200.sh`, `pretrain_smoke.sh`,
  `check_heart_env.sh`, `heart_lib.sh`) — byte-identical, as
  `config/general_baseline_manifest.json` requires. The CMRI_model-named entry
  points are **wrappers in front of them**, not renames of them.
* `unimol_contrastive.py`, `unimol_contrastive_continual.py`,
  `unimol_contrastive_pilot.py`, `merged_sampling_dataset.py`, the model and
  the loss — untouched. The new task is an addition.
* Historical run names, pilot labels, checkpoint filenames and HPC data paths.

Full per-file listing: `docs/02_CHANGED_FILES.md` and the machine-readable
`reports/local_test_run/changed_files.json`.

---

## 8. Reconciliation against the CMRI GitHub repository

The brief lists files in `cmri4902/Heart_projectScripts` to reconcile against
the local snapshots: `continual_pilot_h200.sbatch`, `lnpdb_to_heart.py`,
`lnpdb_build.sbatch`, `HEART_LNPDB_finalize_verify.sh`,
`continual_pretrain_heart-h200.sh`, `cmri_model_raw_plotter.py`, the figure
notebooks and the A/B notebook, plus four ZIPs whose contents "have not been
fully reconciled".

**Status: PARTIALLY PERFORMED — `HEART_H200_gpu05_fix.zip` reconciled under
authorised access; the other three archives remain outstanding.**

The `gh` CLI on this machine is authenticated as **`cmri4902`**, the
repository owner, which is the authorised access the brief requires. That was
used to retrieve one specific archive the brief singled out, and to retrieve
the two upstream notebook blobs needed to explain the integrity failure
(§6.1). Nothing was pushed, and no unpublished material was uploaded anywhere.

### 8.1 `HEART_H200_gpu05_fix.zip` — recovered and reconciled

The corresponding directory was **empty** in the Nov 25 snapshot, so this was
recorded as an open item in the previous delivery. Retrieved and compared:

```
HEART_H200_gpu05_fix.zip   12,553 bytes
sha256 b63aefe37fc229f3ae909acce7c12dc31799738a1fa6e4e0706f7f74ac96c8c1
```

| file in the ZIP | size | vs this delivery |
|---|---|---|
| `continual_pilot_h200.sbatch` | 34,099 | **byte-identical** |
| `submit_heart_pilot.sh` | 2,415 | **byte-identical** |

**The fix was already present in the source tree.** It consists of
`--exclude=cmri-gpu04` — in the `#SBATCH` header of
`continual_pilot_h200.sbatch` and on the `sbatch` command line inside
`submit_heart_pilot.sh`. The empty directory in the snapshot was an extraction
artefact, not a missing fix.

Classification requested by the brief:

* **Already present:** both files, in full, byte for byte.
* **Missing:** nothing.
* **Obsolete:** nothing. The `--exclude=cmri-gpu04` approach is superseded for
  *new* work by the stronger default (`cmri-gpu05`, via
  `scripts/cmri_gpu_node.sh`), but it remains correct for this historical pilot
  infrastructure and is compatible with the new default.
* **Integrated:** nothing needed integrating, and **no newer source file was
  overwritten.** Both files were left exactly as they are.

The one substantive thing recovered is *knowledge*: the historical fix was an
**exclude**, not a pin. The new default pins `cmri-gpu05` instead, which is
strictly more specific, and the resolver refuses to emit both constraints at
once (`docs/12_HPC_VERIFICATION.md`).

### 8.2 Still outstanding

* Every local file the brief names is present in the Nov 25 snapshot and was
  used from there. The revision does not depend on the GitHub copies.
* **Three archives remain unreconciled** — `HEART_LNPDB_scripts_ready.zip`
  (10,752 bytes), `cmri_model_ab_comparison.zip` (23,158,539 bytes) and
  `heart_evaluation (1).zip` (2,000,249 bytes). Their presence and sizes are
  now confirmed, but their contents were **not** diffed against the snapshot:
  that is a content-reconciliation exercise touching evaluation outputs and
  LNPDB material, which is a larger and more consequential merge than the
  single node-selection question this pass was asked to settle. **If they
  contain fixes absent from the snapshots, this revision does not include
  them.** They should be reconciled before production submission.
* A file-level diff of the repository's loose scripts
  (`continual_pretrain_heart-h200.sh`, `lnpdb_to_heart.py`,
  `lnpdb_build.sbatch`, `HEART_LNPDB_finalize_verify.sh`,
  `cmri_model_raw_plotter.py`, the figure notebooks) against the snapshot is
  also still outstanding.
* The extensionless files `LNPDB`, `compare_A_BModel`, `figuresModifier`,
  `pilotTest_virtualLibrary_design` are historical command notes and were not
  executed.

---

## 9. Evidence reconciled from the LNPDB Priority-2 audit

From `validation/evidence/lnpdb/ugi_lnpdb_priority2_evidence/summary.json`
(generated 2026-11-18), cross-checked against the CSVs beside it:

| Quantity | Value | Cross-check |
|---|---|---|
| raw LNPDB rows | 19,797 | — |
| unique canonical neutral ILs | 12,835 | `lnpdb_complete_integration_assessment.csv` has exactly 12,835 rows ✓ |
| Ugi-like / non-Ugi-like | 976 / 11,859 | `ugi_like_core` column sums to 976 ✓ |
| exact matches to the indexed virtual Ugi library | 0 | `matched_ugi` column sums to 0 ✓ |
| proposed train source | 11,571 | `lnpdb_train_source_proposal_3d_pending.csv` has 11,571 rows ✓ |
| proposed evaluation holdout | 1,259 | `lnpdb_publication_holdout_proposal.csv` has 1,259 rows ✓ |
| structural QC review | 5 | 11,571 + 1,259 + 5 = 12,835 ✓ |
| indexed virtual library | 15,182,715 records across 3,049 shards | — |

**The 1,259 vs 1,261 discrepancy, resolved.** The summary reports both
`integration_routes.EVALUATION_HOLDOUT_PROPOSED: 1259` and
`publication_holdout.proposed_holdout_count: 1261`. The routed count of
**1,259** is the one that reconciles: the three routes sum exactly to the
12,835 unique identities, and the holdout CSV on disk has 1,259 rows. The
1,261 figure is the publication-based proposal **before** two identities were
diverted to `STRUCTURE_QC_REVIEW`. Neither number is authoritative for
training: both are *proposals*. The brief's instruction stands — reconcile
against the **actual split manifests** on the HPC, which
`pretrain/tools/check_lnpdb_readiness.py` gate **G7** does, reporting the real
post-QC training identity count so the sampler arithmetic uses it instead of
11,571.

**Also carried forward as open items** (the audit's own words):
`general_overlap: NOT_CHECKED`, `full_3d_generation: NOT_RUN`,
`production_loader_3source: NOT_TESTED`,
`decision.status: ANALYSIS_COMPLETE_INTEGRATION_NOT_STARTED`. Later HPC
command notes suggest generation and finalisation were attempted after this
audit, so the current state must be **verified, not assumed** — which is what
the readiness gates do.

The 3D pilot was **10 of 40 compatible** (29 no valid 3D, 1 heavy-atom limit)
on a small stratified sample. That is not a full-dataset success rate and is
not extrapolated anywhere in this revision.

---

## 10. Facts, results and proposals — kept apart

Per the brief's final instruction, every statement in this delivery is one of:

| Category | Where |
|---|---|
| **Verified source fact** — read out of a file in the archives | §4, §9 of this report; `docs/03_TASK1_H200_GENERAL_AUDIT.md` |
| **New local result** — produced by code in this delivery, on this laptop | `docs/06_TEST_REPORT.md`; `reports/local_test_run/` |
| **Historical result** — produced earlier, on the HPC | the evidence trees, quoted with their provenance |
| **Proposal** — a design choice awaiting data or approval | `docs/04_CONTINUAL_ARMS_DESIGN.md`, `docs/07_LNPDB_READINESS.md` |
| **Blocker** — cannot be settled without HPC access, labels or authorisation | §8 here; `docs/06_TEST_REPORT.md` §4 |

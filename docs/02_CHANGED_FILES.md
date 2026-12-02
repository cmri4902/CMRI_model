# Changed-file report

## v0.1.0-rc2 delta (against `v0.1.0-rc1`)

Exact list and reasons: `docs/14_RC2_INTEGRATION_REPAIR.md` §7.

* **Modified, 11:** production `unimol/data/source_weighted_dataset.py`,
  `unimol/tasks/unimol_contrastive_lipid_sources.py` and
  `pretrain/scripts/cmri_model_arm_lib.sh`; tool
  `pretrain/tools/verify_cmri_model_hpc.py`; config
  `config/cmri_model_paths.yaml`; test
  `tests/integration/test_cmri_arm_batch_composition.py`; records
  `AI_USE.md`, `CHANGELOG.md`, `docs/00_STATUS.md`, `docs/02_CHANGED_FILES.md`
  and `docs/06_TEST_REPORT.md`.
* **Added, 4:** `pretrain/scripts/cmri_rc2_hpc_verify.sh`,
  `tests/test_cmri_rc2_regressions.py`,
  `tests/integration/test_cmri_arm_trainer_e2e.py` and
  `docs/14_RC2_INTEGRATION_REPAIR.md`.
* **Removed:** 0.

**No protected file changed** (`test_no_protected_general_file_changed`).
The tables below describe the rc1
delivery and were not regenerated.


Computed by hashing every file in the delivered tree against the pristine ZIP
extraction. Machine-readable version with full sha256 for every entry:
`reports/local_test_run/changed_files.json`.

Regenerated after the final-configuration pass (derived General replay in both
arms) on top of the review-response pass (Slurm spool resolution, the
resource-guard contract, the real batch-iterator test, production-scale
verification, holdout safeguards). `__pycache__`, `.ipynb_checkpoints` and
`.pytest_cache` are excluded as build artifacts.

| Root | Added | Modified | Removed | Unchanged |
|---|---|---|---|---|
| `heart-molecular-pretraining/` | 24 | 17 | **0** | 363 |
| `validation/` | 19 | **0** | **0** | 104 |
| delivery root (new files only) | 69 | — | — | — |

**Nothing was removed from either sibling root, and the entire `validation/`
tree is unmodified** — the 19 additions are new scripts, tests and notebooks.

The 69 delivery-root files are all new and none of them is part of either
pristine root: 15 `docs/`, 6 `tools/`, 1 `config/`, 19 `reports/`
(regenerable run output), 24 `publication/` (output-stripped notebook
mirror), and 3 at the top level (`README.md`, `CHANGELOG.md`, `.gitignore`).

**Final-configuration pass.** No file was added or removed; the counts are
unchanged. Six files already in the added set were CHANGED to carry the
derived General replay:

| Path | Change |
|---|---|
| `model/unimol/data/source_weighted_dataset.py` | `derive_general_replay_fraction()`, `arm_presentation_fractions()`, `count_lmdb_records()`, `ReplayDerivationError` |
| `model/unimol/tasks/unimol_contrastive_lipid_sources.py` | `--general-replay-mode reference-weights` and the reference weights; source order general/lnpdb/virtual so General is matched per group; derivation provenance in the report |
| `model/pretrain/scripts/cmri_model_arm_lib.sh` | `cmri_derive_general_replay()`, the fraction and its counts in the fingerprint, `--compare` mismatch warnings |
| `model/pretrain/tools/check_source_sampler.py` | `--derive-replay` preflight; per-group bound corrected to `k-1` for the residual absorber |
| `model/pretrain/tools/verify_cmri_model_hpc.py` | checks 7/9 exercise the three-source mixture; check 8 derives and verifies the fraction |
| `model/pretrain/tools/check_experimental_holdout.py` | `--general-data`: the replayed General set is a pretraining source and must be audited |

Plus the two arm launchers' headers and five test modules. Earlier:
`heart-molecular-pretraining/` additions went 18 → 24; the six new files are listed in §1 under "Slurm spool
resolution" and "Scientific safeguards". **No file moved from unchanged to
modified**: the 17 modified files are the same 17 as before, and the protected
General sources are still byte-identical (the one baseline failure is the same
two notebooks, unchanged). Earlier, additions went 15 → 18. The three newly listed are `bin/cmri_model`,
`scripts/check_cmri_model_env.sh` (both present earlier but omitted from the
table) and **`scripts/cmri_gpu_node.sh`**, the shared GPU node resolver added
by the corrective pass. The 17 modified files are unchanged in number;
`config/heart_v2.yaml`, `scripts/lipid_library/04_conformers_pool.sh`,
`scripts/check_h200_cuda.sbatch` and
`tests/integration/test_v2_slurm_config.py` were already in that set and were
touched again for the `cmri-gpu05` default.

---

## 1. `heart-molecular-pretraining/` — added (24)

### Training-side implementation

| Path | What |
|---|---|
| `model/unimol/data/source_weighted_dataset.py` | the source-weighted sampler: exact integer per-group composition, `ConcatLMDBDataset` for fixed held-out splits |
| `model/unimol/tasks/unimol_contrastive_lipid_sources.py` | the new task for both arms; subclasses the continual task, registers no new model/arch/loss |

### Entry points

| Path | What |
|---|---|
| `model/pretrain/scripts/continual_virtual_only.sh` | arm A — `CMRI_model-Ugi` |
| `model/pretrain/scripts/continual_virtual_lnpdb.sh` | arm B — `CMRI_model-Ugi-LNPDB` |
| `model/pretrain/scripts/cmri_model_arm_lib.sh` | shared arm setup, plan, fingerprint, pre-flights, submission gate |
| `model/pretrain/scripts/continual_pretrain_cmri_model-h200.sh` | wrapper → `continual_pretrain_heart-h200.sh` |
| `model/pretrain/scripts/pretrain_cmri_model-h200.sh` | wrapper → `pretrain_heart-h200.sh` |
| `model/pretrain/scripts/pretrain_cmri_model.sh` | wrapper → `pretrain_heart.sh` |
| `model/pretrain/scripts/pretrain_cmri_model_smoke.sh` | wrapper → `pretrain_smoke.sh` |
| `model/pretrain/scripts/check_cmri_model_env.sh` | wrapper → `check_heart_env.sh` |
| `bin/cmri_model` | orchestrator under the CMRI_model name; `bin/heart` retained |

### Pre-flight tools and tests

| Path | What |
|---|---|
| `model/pretrain/tools/check_source_sampler.py` | schedule arithmetic (`--plan-only`, no torch) and realised composition from the real loader |
| `model/pretrain/tools/check_lnpdb_readiness.py` | gates G1–G7; fails closed |
| `model/pretrain/tests/test_cmri_model_sampler.py` | 28 tests |
| `model/pretrain/tests/test_cmri_model_scripts.py` | 50 tests (43 + the 7 GPU node tests of the corrective pass) |

### Slurm spool resolution (review response, P0)

| Path | What |
|---|---|
| `model/pretrain/scripts/cmri_checkout.sh` | **the** checkout resolver. `sbatch` runs a spooled COPY of a script, so `$(dirname "${BASH_SOURCE[0]}")` is the spool directory and every sibling resolved that way is missing. Precedence `CMRI_MODEL_REPO` > `HEART_REPO` > `scontrol Command=` > the script path, each validated before it is accepted; a SET-but-invalid override is fatal rather than a silent fallback. Mirrors `heart_find_repo()` in `heart_lib.sh`, the historical engine's Slurm-aware resolver |
| `model/pretrain/scripts/cmri_checkout_bootstrap.inc` | the canonical few lines that locate `cmri_checkout.sh` before anything can be sourced from the checkout. Byte-identical in every spoolable wrapper; a test fails if a copy drifts |
| `model/pretrain/tests/test_cmri_slurm_spool.py` | 21 tests: the real wrappers are copied into a temporary Slurm spool directory with `SLURM_JOB_ID` set and `scontrol` mocked, and must still reach the engine in the checkout. Also the guard contract (below). **Nothing is submitted** |

### Scientific safeguards (review response, P1)

| Path | What |
|---|---|
| `model/pretrain/tools/check_experimental_holdout.py` | read-only: are the reserved ~1,056 experimental identities absent from BOTH arms' training LMDBs? Matches on canonical SMILES, counts records and identities separately, and exits **3 UNRESOLVED** when the reserved list is missing instead of reporting a clean holdout. `--verify-arm-a-eval` checks structurally that arm A can be *evaluated* on held-out LNPDB without LNPDB entering its training sampler |
| `model/pretrain/tests/test_cmri_holdout_and_scale.py` | 22 tests for the holdout tool's refusals and for the production-scale verification wiring |
| `model/pretrain/tests/integration/test_cmri_arm_batch_composition.py` | 8 tests through the **real** task, dataset wrappers, `get_batch_iterator` and collater — group size, the two aligned views, arm B's 22/23 LNPDB, zero LNPDB in arm A, the derived General replay present and matched in both arms, epoch transitions, resume, records vs identities. Needs torch + unicore + rdkit, so it **skips locally and has not been executed**; check 5 runs it on the HPC |

### GPU node policy and HPC verification

| Path | What |
|---|---|
| `model/pretrain/scripts/cmri_gpu_node.sh` | **the one** GPU node resolver. Default `cmri-gpu05`; precedence `CMRI_GPU_NODELIST` > `CMRI_GPU_EXCLUDE` > `CMRI_GPU_DEFAULT_NODE` > scheduler; refuses contradictory constraints. Sourced by `cmri_model_arm_lib.sh` (both arms) and the verification driver, so they cannot drift apart |
| `model/pretrain/scripts/verify_cmri_model_hpc.sh` | driver for the nine HPC checks; `--login`, `--print-submit`, `--submit`. Deliberately carries no `#SBATCH --nodelist` |
| `model/pretrain/tools/verify_cmri_model_hpc.py` | the checks themselves — reports, repairs nothing, references no installer (enforced by a test). **Now ten checks**: check 9 is a production-scale step at batch **448** in the production `--fp16` precision with peak-GPU-memory and OOM reporting; the cheap batch-8 diagnostic stays as check 7. Both build their arm argv from one `arm_training_argv()` so they cannot drift, and both pass the validated 3D conformer policy |

## 2. `heart-molecular-pretraining/` — modified (17)

### Functional (3)

| Path | Change | Backward compatible? |
|---|---|---|
| `model/pretrain/scripts/continual_pretrain_heart-h200.sh` | additive hooks `HEART_CONTINUAL_TASK`, `HEART_RUN_SUBDIR`, `HEART_VALID_SUBSET`, `HEART_SOURCE_ARGS`; accepts the `runs/h200/CMRI_model` output root; records the task in the stage marker | **Yes** — every default reproduces the historical command exactly, asserted by `test_engine_defaults_are_the_historical_behaviour`. Explicitly permitted by `general_baseline_manifest.json` `modifiable_patterns` |
| `model/pretrain/tools/check_continual_registry.py` | additive `--task` / `--require-option` | **Yes** — defaults unchanged. Also in `modifiable_patterns` |
| `config/heart_v2.yaml` | Slurm `job_name` values → `cmri-model-*` | job names only; no resource, path or science value changed |

### Slurm job names only (12)

`model/pretrain/scripts/check_h200_cuda.sbatch`,
`model/pretrain/scripts/lipid_library/{01_building_blocks,02_enumerate_array,03_dedup,03b_partition,04_conformers_array,04_conformers_pool,05_finalize,06_verify_library}.sh`,
`model/pretrain/scripts/lipid_library/lnpdb_build.sbatch`,
`HEART_LNPDB_Adapter/lnpdb_build.sbatch`,
plus `bin/heart` (a trailing comment pointing at `bin/cmri_model`).

Each header was changed in lockstep with `config/heart_v2.yaml` so the
one-source-of-truth test still passes.

### Tests (2)

| Path | Change |
|---|---|
| `model/pretrain/tests/test_continual_scripts.py` | updated for the intentional parameterisation; now also asserts the DEFAULTS are unchanged |
| `model/pretrain/tests/integration/test_v2_slurm_config.py` | job-name expectations updated; scan narrowed to submittable files; `lnpdb_build.sbatch` exempted by name as a recorded open item (`docs/06_TEST_REPORT.md` §3.2) |

## 3. `validation/` — added (19), modified 0

| Area | Files |
|---|---|
| reusable scripts | `cmri_ntxent.py`, `evaluate_contrastive_batch448.py`, `atom_reconstruction_averages.py`, `cmri_figure_style.py`, `figure1_revision.py`, `update_figure_index.py`, `cmri_source_config.py`, `transfection_prediction.py`, `smoke_ntxent_h200_archive.py` |
| tests | `conftest.py` + 6 test modules (146 tests) |
| notebooks | `figures/CMRI_Model_Figure1_PI_revision.ipynb`, `lnpdb/CMRI_Model_AB_comparison_repaired.ipynb`, and `lnpdb/CMRI_Model_AB_comparison.ipynb` merged from `notebooks.zip` with its executed outputs intact |

## 4. Delivery root — added

68 new files, none of them part of either pristine root:

| Group | Count | Contents |
|---|---|---|
| top level | 3 | `README.md`, `CHANGELOG.md`, `.gitignore` |
| `config/` | 1 | `cmri_model_paths.yaml` |
| `tools/` | 6 | `cmri_model_paths.py`, `repo_audit.py`, `naming_audit.py`, `verify_checkpoint_compatibility.py`, `strip_notebook_outputs.py`, **`explain_baseline_mismatch.py`** (corrective pass: read-only integrity forensics) |
| `docs/` | 15 | `00_STATUS.md` … `11_FIGURE_PANEL_MAPPING.md`, `CMRI_MODEL_NAMING_AUDIT.md`, plus **`12_HPC_VERIFICATION.md`** and **`13_INTEGRITY_BASELINE.md`** |
| `reports/` | 20 | regenerable run output: `local_test_run/`, `integrity/baseline_mismatch.json` and `review_package_manifest.json` |
| `publication/` | 24 | output-stripped notebook mirror (`notebooks_source/`) |

---

## 5. Protected files — verified untouched

Byte-identical to the Nov 25 snapshot:

* `model/pretrain/scripts/pretrain_heart.sh`, `pretrain_heart-h200.sh`,
  `pretrain_smoke.sh`, `check_heart_env.sh`, `heart_lib.sh`
* `model/unimol/tasks/unimol_contrastive.py`,
  `unimol_contrastive_continual.py`, `unimol_contrastive_pilot.py`
* `model/unimol/models/unimol_contrastive.py`,
  `model/unimol/losses/unimol_contrastive.py`,
  `model/unimol/data/merged_sampling_dataset.py`
* `model/pretrain/scripts/continual_pilot_h200.sbatch`
* `config/general_baseline_manifest.json`
* every file under `summary_figures/`, `runs/`, `docs/` (the original ones),
  `validation/evidence/`, `validation/figures_for_slides/`,
  `validation/logs/`, `validation/maintenance/`, `validation/slurm/`,
  `validation/notebooks/` (the 10 originals)

The original four ZIP archives and `CMRI_model_REVISION_HANDOFF.md` remain in
the parent working directory, untouched.

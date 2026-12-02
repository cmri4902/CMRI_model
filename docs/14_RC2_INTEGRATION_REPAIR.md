# v0.1.0-rc2 — continual-pretraining integration repair

Baseline: `v0.1.0-rc1` (`23d6696`). Input: the HPC debugging package
`cmri_debug_audit.zip` (five files, read in full). **Nothing was submitted,
trained, pushed, uploaded or tagged. No checkpoint, LMDB or HPC file was
touched. The scientific configuration is unchanged.**

**Status: NOT production-ready. Nothing in rc2 has run on the HPC yet.** A
targeted subset ran on a CPU workstation against the pinned Uni-Core (§8.1),
and the full local suite was stopped part-way (§8.2). Runtime verification is
the HPC's job: `scripts/cmri_rc2_hpc_verify.sh` (§9, §10).

---

## 1. Why this revision exists

On the HPC, all 11 tests of
`tests/integration/test_cmri_arm_batch_composition.py` failed at the same
line: the first defect hid every later one. Fixing one error per HPC round
would have taken at least four more rounds.

This pass rebuilt the HPC conditions locally instead: torch 2.2.2 (CPU),
rdkit 2024.09.6, numpy 1.26.4, lmdb 1.4.1 and **Uni-Core at the pinned
`ace6fae`** (the same commit as
`/home/ypan/heart_liver/model_train/third_party/Uni-Core`). Then it peeled the
layers one at a time on `rc1 + the HPC patch`:

| Layer | Failure (reproduced locally, same as the HPC log where the HPC got that far) |
|---|---|
| 1 | `AttributeError: 'Add2DConformerDataset' object has no attribute 'epoch_group_offset'` (11/11). **Identical to `batch_iterator_tests.log`** |
| 2 | `TypeError: UnicoreTask.get_batch_iterator() got an unexpected keyword argument 'max_sentences'` (9/11) |
| 3 | `AssertionError: no id field in the collated batch: ['net_input', 'target']` and `expected two views ... found 1` (9/11) |
| 4 | the 1e-6 tolerance against a 40-update fixture run; the HPC patch had loosened it to `2/(max_update*group_size)` |

Layers 3 and 4 never reached the HPC. They would have been the next two
rounds.

## 2. Root-cause analysis

| # | Defect | Kind | Root cause | Fix |
|---|---|---|---|---|
| D1 | `lipid["products"]` | test | `full_lipid_pipeline()` returns `products_dir` | HPC patch adopted |
| D2 | `arm_data["ugi"]["lmdb"]` | test | the key is `lmdb_dir` | HPC patch adopted |
| D3 | test tolerance vs integer sampling | test, and a design gap (D9) | 40×8 = 320 presentations make 1e-6 unattainable | **HPC patch NOT adopted**: it weakened the tolerance. Replaced by D9 |
| D4 | `set_epoch(None)` → `TypeError` | **production** | `Add2DConformerDataset.__init__` calls `self.set_epoch(None)`; `BaseWrapperDataset` forwards it to the sampler, which ran `int(None)`. The train split never loaded. | `None` is a no-op that keeps the active epoch. `epoch < 1` now raises. HPC patch adopted and extended |
| D5 | `mask_prob=0.0` | test | `MaskPointsDataset.__init__` asserts `0.0 < mask_prob < 1.0` (`unimol/data/mask_points_dataset.py:29`) | production 0.15 (HPC patch adopted); the test now uses the production argv |
| D6 | epoch check given the wrapper | **production** | `load_dataset` rebinds `raw_dataset` to the `Add2DConformerDataset` before calling `_verify_epoch_propagation(dataset, raw_dataset)` | the task keeps `self._train_sampler`. The check refuses anything that is not the sampler, and still runs on every load. It also proves `set_epoch(None)` cannot move the schedule, and it restores the epoch it found on the **whole** chain |
| D7 | `max_sentences` / `max_tokens` | test | the pinned Uni-Core's `get_batch_iterator` takes `batch_size` (`unicore_interfaces.txt`) | `batch_size=`. No other caller in the tree used the old names |
| D8 | stale record cache across epochs | **production, latent** | `SourceWeightedLMDBDataset.__getitem__` was `@lru_cache`d on `idx` alone, but the record behind an index depends on the epoch. Up to 16 records read just before `set_epoch(n)` were served after it as the old epoch's molecules | cache keyed on `(epoch_offset, idx)`. Practically unreachable at batch 448, because a whole batch evicts the 16 entries first. Reachable at fixture scale, and a test now pins it |
| D9 | the 1e-6 check over the wrong horizon | **production** | `_build_train_source` checked the tolerance over **this invocation's** `--max-update`. A 200-update smoke run (89,600 presentations) misses 1e-6 by rounding alone. So does segment 1 of the early-checkpoint workflow (`--max-update 1000`) for **~55% of plausible measured counts**: it passes for the historical counts only by luck (8.8e-8), but fails at e.g. N_general = 18,837,394 (1.02e-6). A real production job could have refused to start at segment 1 | `--source-schedule-horizon-updates`. See §3 |
| D10 | stale `general_presentation_fraction: 0.0` | config | the superseded zero-replay setting survived in `config/cmri_model_paths.yaml` | removed and replaced. See §5 |
| D11 | the paired-view test compared masked tokens | test | with independent views and mask 0.15, the two views' `src_tokens` differ by design | identity and order are checked on `smi_name` rows i and B+i and on the **unmasked** token sequence (masked positions restored from `tokens_target`). Independence is checked separately |
| D12 | the tests assumed the collater's structure | test | `PairSampledNestedDictionaryDataset.collater` concatenates the views along the batch axis: 2B rows, view 0 first. It has no `id` field and no second `net_input` | the structure is now asserted from the real collater. Indices come from the iterator's own `frozen_batches` |

D4 and D6 were blocking: the train split could not load at all. D9 could have
stopped a production run at segment 1. D8 could not corrupt a production run
at batch 448, and is fixed because the guarantee should not depend on batch
size.

## 3. The tolerance, handled mathematically (D3/D9)

The schedule gives source *s* `floor((g+1)·B·f) − floor(g·B·f)` molecules in
group *g*. Summed over *G* groups this telescopes to `floor(N·f)` with
`N = G·B`. So for any scheduled source,

    0 ≤ f − floor(N·f)/N < 1/N,

and the absorbing source deviates by less than `(k−1)/N`. **No integer
allocation of N presentations can beat `dist(N·f, ℤ)/N`.**

| Invocation | N | rounding bound (3 sources) | General deviation at the historical counts | vs 1e-6 |
|---|---:|---:|---:|---|
| smoke, 200 updates | 89,600 | 2.2e-5 | **2.32e-6** | fails, from rounding alone |
| segment 1, 1,000 updates | 448,000 | 4.5e-6 | 8.8e-8 (fails for ~55% of nearby counts) | depends on luck |
| production, 200,000 updates | 89,600,000 | **2.2e-8** | 9.8e-9 | always met |

So the smoke failure is purely integer rounding. At the production horizon,
1e-6 is met for **any** derived fraction (tested on 200 random fractions × 2
arms).

The fix separates two questions that rc1 had merged:

1. **The contract.** The tolerance is checked over the **schedule horizon**,
   the production budget of 200,000 updates. It is still **1e-6**, unchanged.
   The arm launcher passes `--source-schedule-horizon-updates "$CMRI_MAX_STEPS"`
   on every invocation, including smoke and segment 1. The verifier's argv
   does the same. Without the flag, the horizon is `--max-update`, which is the
   old strict behaviour.
2. **This invocation.** A shorter run executes the **first groups of the same
   deterministic schedule**; `max_update` does not change any group. Its
   per-source totals must **equal** the integer schedule exactly: the summed
   per-group counts must equal `floor(N_p·f)`, and the absorbing source gets the
   remainder. That is an integer equality, stricter than any tolerance. The
   realised deviation is reported with its rounding bound, and must lie below
   that bound.

A horizon shorter than the run is refused. Both results go into
`source_mixture_report.json` under `schedule_check`.

## 4. Scientific configuration — full comparison

LUMI-lab is read from the public repository at `611e02b`
(`model/pretrain/pretrain.sh`, `model/pretrain/continual_pretrain.sh`,
`model/unimol/tasks/unimol_contrastive_mixed_sampling.py`). The H200 General
values come from the checkpoint's recorded `args` (`docs/01` §4). The CMRI
values are what `continual_pretrain_heart-h200.sh` (protected, unchanged) and
`cmri_model_arm_lib.sh` pass, as asserted by
`tests/test_cmri_rc2_regressions.py`.

| Parameter | LUMI general | H200 General (frozen) | LUMI continual | CMRI arms (frozen) | rc2 change |
|---|---|---|---|---|---|
| updates | 1,000,000 | 1,000,000 | 200,000 | 200,000 | none |
| batch size | 448 | 448 | 448 | 448 (= contrastive group) | none |
| lr | 1e-5 | 1e-5 | 2e-5 | 2e-5 | none |
| warmup | 10,000 | 10,000 | 1,000 | 1,000 | none |
| weight decay | 1e-4 | 1e-4 | 1e-4 | 1e-4 | none |
| mask prob | 0.15 | 0.15 | 0.15 | 0.15 | none |
| contrastive weight | 10 | 10 | 10 | 10 | none |
| masked-atom weight | 1 | 1 | 0.5 | 0.5 | none |
| coordinate weight | 5 | 5 | 1 | 1 | none |
| distance weight | 10 | 10 | 5 | 5 | none |
| x-norm / pair-norm | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | none |
| precision | fp16 (scale 4, window 256) | fp16 | fp16 (4/256) | fp16 (4/256) | none |
| optimizer | Adam (0.9, 0.99), eps 1e-6, clip 1.0, polynomial decay | same | same | same | none |
| architecture | `unimol_contrastive_base`, 64 heads | 15 layers / 512 / 64 heads, 48,144,227 params | same | same checkpoint | none |
| views | identical (dropout only) | identical | identical | **independent** (approved, HEART P3) | none |
| General replay | — | — | data weight 0.5 | `p_general` derived from weights 0.5 / 1.0 and measured counts (~38.33%) | none (now also in config) |
| LNPDB | — | — | — | arm A 0%, arm B 5%, taken from the virtual share | none |
| source-fraction tolerance | — | — | — | 1e-6 | **now over the 200,000-update horizon** |

## 5. Configuration consistency (D10)

`config/cmri_model_paths.yaml` → `training.general_presentation_fraction: 0.0`
contradicted the approved design.

* **Consumers.** None. `tools/cmri_model_paths.py` (`load`, `describe`) reads
  only `paths:`. The two notebooks that load the file read only
  `evaluation_output_root`, `historical_evaluation_root`, `general_checkpoint`,
  `historical_pilot_runs`, `source_checkout` and `unicore_src`. No launcher,
  task or tool reads `training:`. The stale value **could not** have changed a
  run, but it misinformed anyone reading the contract.
* **Reconciled.** The key is replaced by `general_replay_mode:
  reference-weights`, the two reference weights (0.5 / 1.0) and
  `source_fraction_tolerance: 1.0e-6`, with the derivation formula written out
  in a comment. **No replay percentage appears anywhere.** The comment marks
  the block informational. A test keeps it in agreement with the launcher and
  fails if a float `general_*` share is reintroduced.

## 6. LUMI-lab fidelity report

### 6.1 Exact reproduction of LUMI-lab (unchanged by rc2)

* The continual hyperparameters in §4, value for value, against
  `continual_pretrain.sh`.
* The General model, architecture, loss and objective. The **69 protected
  General files** are untouched: `test_no_protected_general_file_changed`
  proves every one is upstream-identical, approved-migration-identical, or
  (for the two notebooks pending a CMRI decision, `docs/13`) byte-identical to
  its recorded rc1 state.
* The view pipeline (conformer sampling, hydrogen removal, cropping,
  normalisation, tokenisation, `MaskPointsDataset`, distance/edge features) is
  inherited unchanged from the General task.
* The collater layout and the loss's pairing of row *i* with row *B+i*
  (`encoder_rep.chunk(2)`). It is now asserted on the real collated batch.

### 6.2 CMRI-specific modifications (approved design, not LUMI)

| CMRI | LUMI `unimol_contrastive_mixed_sampling` | Consequence |
|---|---|---|
| General replay **fraction** derived once from the weights and measured counts, then enforced **per group** by an integer schedule | weights subsample a **fixed** subset once per job (`np.random.choice(keys, int(len·w))`); the subset is concatenated and `EpochShuffleDataset`-shuffled, so the composition per batch is random around the same expectation | Same expected proportion. CMRI draws General from **all** N_general records, between groups with replacement (~1.82 presentations per record at the historical counts). LUMI only ever sees the 50% subset (~3.65 per selected record) |
| exact per-group composition, no shuffling of the index space | random batches | every group has 171 or 172 General molecules; arms match group by group |
| LNPDB, 5% of presentations from the virtual share | absent | the intervention |
| independent views | identical views | HEART P3 |
| fixed, enumerated validation manifests per source, identical digests in both arms | the validation LMDBs are subsampled by the same weights | comparable validation across arms |
| weights-only initialisation from the H200 checkpoint (`init_continual_checkpoint.py`) | copies the General `checkpoint_last.pt` into `save_dir` | pre-existing CMRI decision; untouched by rc2 |

**rc2 adds no scientific modification.** Its changes are integration
correctness: epoch handling, cache keying, the tolerance horizon, and tests.

## 7. Changed files

| File | Why |
|---|---|
| `model/unimol/data/source_weighted_dataset.py` | D4: `set_epoch(None)` no-op, `epoch<1` refused. D8: record cache keyed on the epoch. `can_reuse_epoch_itr_across_epochs = False` (explicit; was reached only through `getattr`'s swallowed `AttributeError`). `epoch` property. D9: `summed_schedule_totals()`, `schedule_quantisation_bound()` |
| `model/unimol/tasks/unimol_contrastive_lipid_sources.py` | D6: sampler handle, a stronger epoch check that restores the whole chain. D9: `--source-schedule-horizon-updates` and `_check_schedule()` (horizon contract + exact prefix), `schedule_check` in the report |
| `model/pretrain/scripts/cmri_model_arm_lib.sh` | passes the horizon (`$CMRI_MAX_STEPS`) and tolerance 1e-6. The fingerprint records both; the registry preflight requires the new option |
| `model/pretrain/tools/verify_cmri_model_hpc.py` | check 7/9 argv carries the same horizon and tolerance; check 5 runs the new regression module |
| `model/pretrain/tests/integration/test_cmri_arm_batch_composition.py` | rewritten (D1, D2, D5, D7, D11, D12): production argv through Uni-Core's parser, disjoint source pools, the real collater, epochs, resume, validation subsets, 448 |
| `model/pretrain/tests/integration/test_cmri_arm_trainer_e2e.py` | **new**: the real `unicore-train`, epoch crossing, resume bit-identical |
| `model/pretrain/tests/test_cmri_rc2_regressions.py` | **new**: no-torch regressions, the frozen configuration, protected General files, and that the verification script cannot submit or train |
| `model/pretrain/scripts/cmri_rc2_hpc_verify.sh` | **new**: the single HPC verification run (login stage, GPU stage, one report directory). Submits nothing; prints the GPU sbatch command |
| `config/cmri_model_paths.yaml` | D10 |
| `docs/14_RC2_INTEGRATION_REPAIR.md`, `CHANGELOG.md`, `docs/00_STATUS.md`, `docs/02_CHANGED_FILES.md`, `docs/06_TEST_REPORT.md`, `AI_USE.md` | records |

Not changed: every protected file, including `continual_pretrain_heart-h200.sh`,
`add_2d_conformer_dataset.py`, `unimol_contrastive.py`,
`unimol_contrastive_continual.py`, the model and the loss. Also unchanged:
checkpoints, data, the General configuration, the AI-use trailer and the
source attribution (`LICENSE.LUMI-lab`, `LICENSE.Uni-Mol`,
`THIRD_PARTY_NOTICES.md`).

## 8. Test report — what ran locally, and what did not

**The local machine is for development, static analysis and release
preparation. Runtime verification belongs to the HPC** (instruction of
2026-12-02). The local runs below were made before that instruction, in a CPU
venv in the session scratchpad: torch 2.2.2+cpu, rdkit 2024.09.6, numpy
1.26.4, Python 3.11.7, Windows, and Uni-Core at `ace6fae1c847…`. That is the
**exact HPC commit**; all 13 interface blocks in `unicore_interfaces.txt`
match it verbatim. **None of this replaces the HPC run.**

### 8.1 Executed and passing (targeted rc2 tests)

| Module | Result | Covers |
|---|---|---|
| `test_cmri_arm_batch_composition.py` | **23 passed** | production collater structure; each batch is its scheduled group in order; LNPDB 2 or 3 per 8; arm A with zero LNPDB (none delivered, no LNPDB shard opened, two epochs); General at exactly floor(N·p) in both arms; identical General **molecules** per group in both arms across an epoch boundary; views aligned by identity and order independently of masking; independent masks and coordinates; epoch 2 continuing through one `EpochBatchIterator`; `set_epoch(None)`; the epoch check refusing a wrapper; the epoch-keyed cache; resume mid-epoch, in a later epoch and at an exact boundary; tolerance over the horizon; a short horizon refused; validation subsets; **448-molecule groups: 171/172 General, 22/23 LNPDB (arm B), 0 (arm A)** |
| `test_cmri_arm_trainer_e2e.py` | **2 passed** | real `unicore-train`, both arms: 7 updates across an epoch boundary, every validation subset, `schedule_check`; a 6 → 7 resume in a new process **bit-identical** to the uninterrupted run |
| `test_cmri_rc2_regressions.py` | **15 passed** (also passes with no torch) | D4, D8, D9 (smoke rounding shown; segment-1 failure shown; 1e-6 attainable at the horizon), D10, frozen configuration in verifier argv, protected launcher and config, protected General files unchanged, verification script cannot submit or train |
| `validation/tests` | **112 passed, 2 skipped** (matplotlib, scikit-learn absent in the venv) | unchanged suite |

**Mutation checks.** Each fix was reverted in a scratch copy and the
integration module re-run. Reverting D8 → 1 targeted failure. D4 → 21
failures. D6 → 21 failures. Taking LNPDB from General → 5 failures.

### 8.2 Stopped before completion — NOT passed

The full `model/pretrain/tests` suite was stopped at **420 of 628** tests
(rc2) and **224 of 600** (rc1 baseline, run only to classify failures). The
logs are preserved. Not run: `test_lipid_pipeline` (part), `test_lmdb_workers`,
`test_model_loss`, `test_notebook`, `test_registry`, `test_review_fixes`,
`test_scripts`, `test_ugi_reaction`, `test_unicore_train_e2e` and
`test_v2_review_fixes`, mostly RDKit conformer generation. **None of them
touches an rc2 file.** They run on the HPC in stage L3a/L3b.

Four failures were recorded in the partial rc2 run. All four are in tests whose
code and fixtures are **byte-identical to rc1** (`git diff v0.1.0-rc1` is
empty for every file involved):

| Test | rc1 | Classification |
|---|---|---|
| `test_v2_continual_integration::test_continual_submission_uses_the_continual_profile_and_ready_library` | fails on rc1 too | pre-existing (Windows environment) |
| `test_v2_continual_integration::test_actual_continual_task_builds_independent_view_batches` | passed in the rc1 run | exercises the protected `unimol_contrastive_continual` task, which rc2 does not touch. Its LUMI-style subsample draws from the **global** NumPy RNG, so the outcome can depend on test order. **Unresolved locally; re-run on the HPC** |
| `test_continual_scripts::test_cpu_scripts_request_no_gpu_and_need_confirmation` | not reached | **passes in isolation** (static sbatch-header check). Order/environment-dependent in the full Windows run; re-run on the HPC |
| `test_continual_scripts::test_launcher_refuses_outside_slurm_without_dry_run` | not reached | runs the protected launcher under Windows bash; re-run on the HPC |

These are not claimed as passes, and not claimed as rc2 regressions either.
The HPC run settles them.

### 8.3 Static checks (local, complete)

`py_compile` of every changed Python file; `bash -n` of
`cmri_model_arm_lib.sh` and `cmri_rc2_hpc_verify.sh`; YAML parse of the
config; every `get_batch_iterator` keyword in the tests exists in the HPC
signature; no `max_sentences` / `max_tokens` anywhere in the tree.

## 9. Remaining HPC-only verification

Everything in this list is **unexecuted on the HPC**. `cmri_rc2_hpc_verify.sh`
runs all of it and writes one report.

| Stage | Where | What |
|---|---|---|
| L0 | login | environment (Python, torch/CUDA build, numpy, rdkit, Uni-Core commit), git commit/tag, **clean tree** (the HPC debug patch must be gone) |
| L1 | login | `py_compile` of every tracked Python file, `bash -n` of every pretrain script, config parse |
| L2 | login, CPU | the rc2 modules of §8.1, in `heart_gpu` on Linux |
| L3a/b/c | login, CPU | every remaining pretrain suite (the ones stopped locally) and the validation suite, including the 4 unclassified tests of §8.2 |
| L4 | login | verifier checks 1, 3, 4, 6, 8: versions, registry, source, **strict checkpoint load**, **measured record counts → derived p_general** and realised composition from the real LMDBs |
| G1 | GPU allocation | verifier checks 1–4, 6–9: fp16 on the node (gpu05 default, live-verified), both arms' forward/backward at batch 8 and at **448 in fp16 with peak memory**, composition |

After both stages pass, and only with CMRI approval: a smoke run of each arm
(`--smoke 200`), which rc1 would have refused (§3), and the two-segment
production start (1,000 → resume). These are training jobs. The verification
script never starts them.

Still open regardless: the LNPDB readiness gates G1–G7 (the new receipts; the
historical 10,311 / 533 counts are not the new gates), the reserved
experimental holdout list, the two protected notebooks (`docs/13`), and CMRI
authorisation for any submission.

## 10. Updated HPC deployment instructions

```bash
# 0. login node. The old HPC source tree (rc1 + the manual debug patch in
#    cmri_debug_audit.zip) is REPLACED by a fresh clone of v0.1.0-rc2. Every
#    production hunk of that debug patch is already in rc2 (set_epoch(None)),
#    as are its test fixes (products_dir / lmdb_dir keys, mask_prob 0.15);
#    its loosened test tolerance is deliberately not (§3). Nothing has to be
#    re-applied by hand after cloning.
module load git/2.42.0 miniconda3/py311_24.1.2
cd /home/ypan/heart_liver/model_train
mv CMRI_model CMRI_model.rc1-hpc-debug      # keep the old tree until rc2 is verified
git clone --branch v0.1.0-rc2 git@github.com:cmri4902/CMRI_model.git CMRI_model
cd CMRI_model && git describe --tags          # -> v0.1.0-rc2
conda activate heart_gpu                       # existing env; nothing is installed

# 1. first test after deployment
cd heart-molecular-pretraining/model/pretrain
python -m pytest tests/integration/test_cmri_arm_batch_composition.py -vv --tb=short

# 2. full login-node stage (CPU; ~1-2 h, dominated by RDKit conformer suites)
bash scripts/cmri_rc2_hpc_verify.sh --login

# 3. GPU stage: print the sbatch command (node from the shared resolver,
#    default cmri-gpu05), review it, then submit it yourself
bash scripts/cmri_rc2_hpc_verify.sh --print-gpu-submit

# 4. bring back the two archives
ls /project/yli4/ypan/heart_evaluation/CMRI_model/rc2_verification/*.tar.gz
```

Each archive holds `summary.md`, `environment.txt`, one log per stage (full
tracebacks, `--durations=25`), JUnit XML and the verifier JSON. Exit code 0
means every stage passed. A skipped test is reported as skipped, never as a
pass.

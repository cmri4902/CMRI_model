# Changelog

## v0.1.0-rc2 (prepared 2026-12-02; NOT tagged, awaiting authorisation) — HPC integration repair

Input: the HPC debugging package `cmri_debug_audit.zip`. Full analysis in
`docs/14_RC2_INTEGRATION_REPAIR.md`. **Nothing was submitted, trained, pushed,
uploaded or tagged; no checkpoint, LMDB, protected file or scientific setting
changed. Not production-ready until the HPC verification in docs/14 §9 runs.**

### Fixed — production code
* `SourceWeightedLMDBDataset.set_epoch(None)` raised `TypeError`
  (`Add2DConformerDataset.__init__` forwards `None`); it is now a no-op that
  keeps the active epoch. `epoch < 1` is refused.
* The load-time epoch-propagation check received `Add2DConformerDataset`
  instead of the sampler. It now gets the sampler, refuses anything else,
  also proves `set_epoch(None)` cannot move the schedule, and restores the
  epoch it found on the whole wrapper chain. Not disabled, not weakened.
* The sampler's record cache was keyed on the index alone although the record
  behind an index depends on the epoch; now keyed on `(epoch_offset, idx)`.
  `can_reuse_epoch_itr_across_epochs = False` is stated explicitly.
* The 1e-6 source-fraction tolerance was checked over the invocation's own
  `--max-update`, so a 200-update smoke run (and segment 1 of a production
  run, for ~55% of plausible record counts) refused to start from integer
  rounding alone. New `--source-schedule-horizon-updates`: the unchanged 1e-6
  is checked over the production horizon (200,000 updates), and a shorter
  invocation is checked to be EXACTLY the integer-schedule prefix. The arm
  launcher and the verifier pass the horizon.

### Fixed — configuration
* `config/cmri_model_paths.yaml`: the superseded
  `general_presentation_fraction: 0.0` is replaced by the derived-replay
  description (mode and reference weights, no percentage). Nothing consumed it.

### Tests
* `tests/integration/test_cmri_arm_batch_composition.py` rewritten: products/
  lmdb keys, `batch_size` API, `mask_prob 0.15`, production argv through
  Uni-Core's own parser, disjoint source pools, the real collater structure,
  view alignment independent of masking, epochs, resume, validation subsets,
  448-molecule groups. 23 tests.
* New `tests/integration/test_cmri_arm_trainer_e2e.py`: the real
  `unicore-train` across an epoch boundary; resume bit-identical (2 tests).
* New `tests/test_cmri_rc2_regressions.py`: no-torch regressions, the frozen
  configuration, protected General files unchanged (14 tests).
* New `scripts/cmri_rc2_hpc_verify.sh`: one HPC verification run per stage
  (`--login` CPU, `--gpu` inside an allocation), everything captured in one
  report directory and archive. It never submits or trains; `--print-gpu-submit`
  only prints the sbatch command.
* The targeted rc2 tests were executed on a CPU workstation against the
  pinned Uni-Core `ace6fae` (exact HPC commit); the full local suite was
  stopped part-way by instruction. **Nothing has run on the HPC yet.**

## 2026-12-01 (later) — FINAL SCIENTIFIC CONFIGURATION: General replay in both arms, derived

Per `CMRI_model_FINAL_SCIENTIFIC_CONFIGURATION.md`, which supersedes every
earlier production requirement specifying **zero** General replay or a fixed
**30%** General replay. **Nothing was submitted, trained, installed or pushed.
General was not retrained and the H200 checkpoint was not touched.** All
deployment fixes, regression tests and historical evidence from the previous
passes are preserved.

### Changed — the production source composition

Both arms now follow the LUMI-lab three-stage framework: general pretraining,
then lipid-domain continual pretraining **with General replay**, then
supervised fine-tuning.

| Source | Arm A `CMRI_model-Ugi` | Arm B `CMRI_model-Ugi-LNPDB` |
|---|---:|---:|
| General | `p_general` (~38.33%) | `p_general` (~38.33%) |
| virtual Ugi | `1 - p_general` (~61.67%) | `0.95 - p_general` (~56.67%) |
| LNPDB | 0% | 5% |

Fractions are of **all molecular presentations**. The 5% LNPDB is taken from
the **virtual** share, so General exposure is identical in both arms. User-
facing names are unchanged; both arms retain General replay.

### Added — the replay fraction is DERIVED, never hardcoded

`p_general` comes from LUMI-lab's reference data weights (General **0.5**,
Virtual **1.0**), which are per-source *dataset sampling fractions*, not batch
percentages:

```
p_general = floor(0.5 * N_general) / (floor(0.5 * N_general) + floor(1.0 * N_virtual))
```

* **`unimol/data/source_weighted_dataset.py`** — new
  `derive_general_replay_fraction()`, `arm_presentation_fractions()`,
  `count_lmdb_records()` and `ReplayDerivationError`. Pure functions, importable
  without torch. The weights are applied **exactly once**, here; the legacy
  `--general-data-weight` / `--lipid-data-weight` path is not used as well, and
  `merged_sampling_dataset` is left untouched for historical reproducibility.
* **`unimol/tasks/unimol_contrastive_lipid_sources.py`** — new
  `--general-replay-mode {explicit,reference-weights}`. Production uses
  `reference-weights`, which counts the real training LMDBs
  (`stat()["entries"]`, no record decoded) and derives the fraction.
  `explicit` remains the default so pilots and existing tests keep their
  historical behaviour. The report now carries the full derivation provenance
  and both cumulative budgets.
* **`tools/check_source_sampler.py`** — new `--derive-replay` preflight mode:
  prints counts, selected counts, `p_general` at full precision, both arms'
  fractions and budgets, writes a receipt, and **refuses** if the two arms
  would not replay the same amount of General data.
* **`scripts/cmri_model_arm_lib.sh`** — derives the fraction before building
  the command, and records the counts, weights, selected counts, derived
  fraction and data path in the matched-configuration fingerprint.
  `--compare` now warns loudly if the arms' General fractions or counts differ.
* With the historical counts the answer is **~38.33%**. No launcher, task or
  config contains that literal — a test enforces it. If the virtual library is
  substituted later, the fraction is recomputed.

### Changed — source order, so General is matched group by group

The last source absorbs each group's rounding residual, so the order is now
**general, lnpdb, virtual**: General and LNPDB are scheduled exactly and the
virtual library absorbs the rounding. Had General absorbed it, the two arms
would differ by ±1 General molecule per group because their LNPDB counts
differ. Per group of 448: general 171 or 172 (**identical in both arms**),
LNPDB 22 or 23 in arm B, virtual 253–255 (arm B) or 276–277 (arm A). Over the
run: 34,345,207 General presentations in **each** arm, 4,480,000 LNPDB in arm
B, 89,600,000 presentations per arm.

### Fixed — the schedule preflight's per-group bound was wrong for three sources

`--plan-only` allowed every source ±1 molecule per group. The residual
absorber inherits the rounding of all the others, so with `k` sources it can
sit up to `k-1` molecules from target; the three-source mixture legitimately
produced 255 virtual against a target of 253.874 and was rejected. The bound
is now `k-1` for the absorber and 1 for each scheduled source, and a
below-target bound is checked too. This is the exact arithmetic bound, **not a
relaxation**: the cumulative fractions are still verified to 1e-6 and come out
exact.

### Changed — verification updated to the final composition

* checks 7 and 9 build their arm argv with
  `--general-replay-mode reference-weights`, so the batch-8 diagnostic and the
  batch-448 fp16 production-scale step both exercise the **three-source**
  mixture that will train, at the production precision, conformer policy and
  optimizer settings. No automatic smaller-batch retry; 448 is never reduced.
* check 8 now performs the derivation against the real datasets, records
  `derived_p_general`, feeds it into the schedule and realised-composition
  checks, and fails if the arms would not match. Without `--data` and
  `--lipid-splits` it WARNs that the fraction must be measured and that
  38.33% must not be assumed.
* `tools/check_experimental_holdout.py` gained `--general-data`: because both
  arms replay General data, the General training set is a pretraining source
  and must be audited for overlap with the experimental holdout. Omitting it
  marks the audit **DEGRADED** — an identity the General checkpoint already
  saw is not an inductive test molecule. The reserved ~1,056-identity list is
  still unavailable, so the holdout remains **UNRESOLVED**.

### Removed — superseded claims

Zero General replay, fixed 30% replay, "100% virtual-only arm A" and "95%
virtual + 5% LNPDB without General replay" are gone from the launchers, the
task, the sampler headers, the holdout tool and the documentation.
`docs/04_CONTINUAL_ARMS_DESIGN.md` §2 is rewritten around the derivation.
Historical pilot configurations and results are preserved as historical facts,
with their labels untouched.

### Tests

Both suites re-run in full. Consolidated: **382 passed, 1 failed (the
explained pre-existing integrity failure), 10 skipped, 76 environment
errors** — validation **148 / 0 / 3 / 0** (unchanged), model side
**234 / 1 / 7 / 76** (was 209).

25 tests added and passing: 8 for the derivation arithmetic and its refusals,
9 for the per-arm composition and the group-by-group matched General schedule,
8 for the launchers' derivation, provenance and fail-closed behaviour. The 8
real-batch-iterator tests remain **written but not executed anywhere** and now
also assert the derived replay is present and matched. The one failure is
still the same two notebooks, so no protected file was touched. `bash -n`:
**39 scripts, 0 failures**. Naming **PASS**; repo **0 tracked restricted
artifacts / 4.4 MiB staged**; checkpoint **5 pass / 1 skipped** (`--static`).
`docs/06_TEST_REPORT.md` §2.15.

**Not verified locally:** the record counts themselves. 18,837,320 general and
15,152,801 virtual are the document's historical figures and are unverified on
the current HPC; every local test supplies them through the documented
override, which the fingerprint labels "NOT measured". **~38.33% is an
expectation until check 8 measures it on the cluster.**

---
## 2026-12-01 — review response: two P0 deployment blockers, three P1 safeguards

An independent code review of `CMRI_model_review.zip` reported production
deployment blockers. All of them were reproduced before being fixed.
**Nothing was submitted, trained, installed or pushed. No protected General
source file was touched** — the baseline-integrity check still fails on the
same two notebooks and nothing else. The frozen scientific configuration is
unchanged: arm A 100% virtual Ugi, arm B 95% / 5%, no general replay, batch
448, 200,000 updates, the same H200 General checkpoint, default node
`cmri-gpu05`.

### Fixed — P0: scripts failed when Slurm spooled them

`sbatch` does not run the file it is handed; it copies the script into the
Slurm spool directory and runs that copy. Inside the job
`$(dirname "${BASH_SOURCE[0]}")` is `/var/spool/slurmd/jobNNNN`, so every
sibling resolved that way was missing and the script exited 1 **after the
allocation was granted**. Reproduced for both reported scripts, and the audit
found four more wrappers with the same pattern.

* **`model/pretrain/scripts/cmri_checkout.sh`** — the one checkout resolver,
  reusing the historical engine's Slurm-aware logic (`heart_find_repo()` in
  `heart_lib.sh`: same `scontrol show job` parse, same validate-before-accept
  rule). Precedence `CMRI_MODEL_REPO` > `HEART_REPO` > `scontrol Command=` >
  the script path. A SET-but-invalid override is **fatal**, never a silent
  fallback to a different tree; a stale `HEART_REPO` cannot redirect a run.
* **`model/pretrain/scripts/cmri_checkout_bootstrap.inc`** — the canonical few
  lines that find `cmri_checkout.sh` before anything can be sourced from the
  checkout. Byte-identical in all six migrated scripts; a test fails if a copy
  drifts.
* Migrated: `continual_pretrain_cmri_model-h200.sh`,
  `verify_cmri_model_hpc.sh`, `pretrain_cmri_model-h200.sh`,
  `pretrain_cmri_model.sh`, `pretrain_cmri_model_smoke.sh`, and
  `check_cmri_model_env.sh` (not spoolable today, fixed anyway). The
  verifier's `--submit` now re-submits the **checkout** path, so Slurm cannot
  record a spool path as `Command=`.
* An unresolvable checkout now fails with a message naming `CMRI_MODEL_REPO`,
  instead of the old "engine script not found".

### Fixed — P0: the arms were refused by the heart_v2 resource guard

The engine runs `python -m heart_v2.guard --profile continual`, which refuses
a job carrying no `HEART_V2_PROFILE` unless `HEART_V2_ALLOW_DIRECT=1`. The
arms submit through `sbatch` directly, so they were refused on arrival
(reproduced: exit 1).

`bin/heart continual --submit` is the validated submission path but is not
parameterisable for two arms: it derives run name and output root from
`config/heart_v2.yaml`, applies `_fixed_checks()` tying `continual.*` to the
LUMI hard-codes, submits the engine rather than the arm wrapper, and passes
none of the arm env. So **the arms reuse the profile mechanism, not its
submitter**: `cmri_model_arm_lib.sh` now exports `HEART_V2_PROFILE=continual`
and `HEART_V2_CONFIG_SHA=<hash at submit time>`, exactly what `bin/heart`
exports.

This is **strictly stronger** than the direct-submission escape: every
allocation check still runs (CPUs, memory, partition, GPU count, GPU type,
node pin), profile identity is now enforced, and the configuration-drift check
— which `ALLOW_DIRECT=1` skips — now applies, so editing
`config/heart_v2.yaml` between submission and job start fails the job closed.
`cmri_v2_config_sha()` fails closed: if the hash cannot be computed the arm
refuses to submit. **The guard was not removed, weakened or bypassed**, and a
test asserts no new script sets `HEART_V2_ALLOW_DIRECT`, `SKIP_GUARD` or
`--no-guard`. Verified against the real guard: passes under a valid simulated
allocation, still refuses wrong CPUs, wrong memory, wrong partition, wrong GPU
count, a missing GPU and a stale config hash.

### Added — P1: what the REAL batch iterator delivers

`tests/integration/test_cmri_arm_batch_composition.py` (8 tests). The review
was right that `check_source_sampler.py --batches` only verifies the sampler's
index space via `source_index_of()` / `locate()`: correct schedule, no
evidence the iterator preserves it. The new module goes through the registered
task, the real dataset wrappers, the task's own `get_batch_iterator` and the
real collater, and checks group size, two correctly aligned views, 22/23 LNPDB
per arm B group, **zero** LNPDB in arm A, no general replay in either, epoch
transitions that do not replay the schedule, resume that continues it, and
records counted separately from canonical identities.

**It needs torch, unicore and rdkit, so it skips locally and has NOT been
executed anywhere.** Check 5 runs it on the HPC. The production contract it
cannot test locally (448, 22/23, exactly 5.000000%) is asserted in
`tests/test_cmri_model_sampler.py`, which runs anywhere.

### Added — P1: production-scale GPU verification (new check 9)

The verifier now has **ten** checks. Check 7 keeps the inexpensive batch-8
diagnostic; new check 9 runs one forward/backward/optimizer step at the
production group size **448** in the production precision (`--fp16
--fp16-init-scale 4 --fp16-scale-window 256`, copied from the launcher) with
the real model configuration, augmentation pipeline and lipid data, and
reports `peak_allocated_GiB`, `peak_reserved_GiB`, `device_total_GiB`,
`headroom_GiB` and `oom`. Memory for the pair representation grows with the
square of the group, so a batch-8 pass says nothing about 448.

An OOM is caught and reported with the measured peak; **448 is never reduced
to make the check pass** (it is the frozen contrastive contract — a smaller
group changes the negatives per anchor and therefore the objective), and under
8% headroom is reported as a failure. Check 9 skips without a GPU and never
reports PASS on CPU. Checks 7 and 9 now build their arm argv from one
`arm_training_argv()` so they cannot drift, and both pass the validated 3D
conformer policy (`--lipid-3d-view` / `--lnpdb-3d-view`), which check 7
previously omitted. Per-arm 200-update smoke commands with isolated run
directories are documented in `docs/08_HPC_EXECUTION.md` §9.

### Added — P1: reserved experimental holdout, reported honestly

**`model/pretrain/tools/check_experimental_holdout.py`** — read-only. Do any
of the reserved ~1,056 experimental identities appear in either arm's training
LMDBs? Matching is on canonical SMILES; records and identities are counted
separately, because one identity can occupy several records.

With no reserved list it exits **3 UNRESOLVED** and prints "This is NOT a
clean holdout", rather than passing. Without rdkit it reports **DEGRADED**,
because a different valid SMILES spelling of a reserved molecule would be
missed. `--verify-arm-a-eval` checks structurally that arm A can be
*evaluated* on held-out LNPDB without LNPDB entering its training sampler
(training is `SourceWeightedLMDBDataset`, validation is `ConcatLMDBDataset`
fixed manifests — separate code paths).

**As delivered this returns UNRESOLVED: the list is not available, so no
leakage-free experimental holdout is claimed.**

### Changed — the arms' validation subsets are no longer described as identical

`docs/04_CONTINUAL_ARMS_DESIGN.md` claimed validation manifests were identical
across arms. They are not: arm A runs `valid,valid_general`, arm B runs
`valid,valid_general,valid_lnpdb`, because arm A has no LNPDB dataset
configured. The claim is corrected, the asymmetry is stated plainly, and a new
§6a describes the post-training comparison on one identical set of fixed
manifests — including held-out LNPDB for arm A, which is the zero-shot
baseline and does not touch arm A's training sampler.

### Bugs this testing found

1. **A single-column reserved list had its header row parsed as a molecule**,
   inflating the reserved identity count by one and comparing a non-molecule
   against the datasets. Found by the mismatch-count test. Fixed.
2. **The first `--verify-arm-a-eval` implementation sliced the task source to
   end-of-file** and so reported a false positive against correct code. Fixed
   to bound each method at the next definition.

### Tests

Both suites re-run in full. Consolidated: **357 passed, 1 failed (the
explained pre-existing integrity failure), 10 skipped, 76 environment
errors** — validation **148 / 0 / 3 / 0** (unchanged), model side
**209 / 1 / 7 / 76** (was 158 / 1 / 6 / 76). *(Superseded by the
final-configuration pass: 382 / 1 / 10 / 76.)*

51 tests added and passing: 21 Slurm-spool and guard, 22 holdout and
production-scale wiring, 2 the 448 production contract, 6 existing
node/wrapper assertions re-pointed at the new resolver. **8 further tests are
written but have not executed anywhere** (the batch-iterator module). The one
failure is still the same two notebooks, so this pass touched no protected
file. `bash -n`: **39 scripts, 0 failures**. Naming **PASS**; repo **0 tracked
restricted artifacts / 4.3 MiB staged**; checkpoint **5 pass / 1 skipped**
(`--static`). `docs/06_TEST_REPORT.md` §2.11–2.14 and §4a.

---
## 2026-11-30 (later) — corrective pass: GPU node policy, gpu05 fix recovery, integrity diagnosis

Four corrective items. **Nothing was submitted, trained or pushed.** No
dependency was installed or upgraded; the `heart_gpu` contract (torch
2.2.2+cu121, CUDA 12.1, numpy 1.26.4, rdkit 2024.09.6, Uni-Core 0.0.1) is
unchanged.

### Added

* **`model/pretrain/scripts/cmri_gpu_node.sh`** — one GPU node resolver for
  all new CMRI_model GPU work. Default **`cmri-gpu05`** (the node where the
  H200 CUDA diagnostic passed; it failed on `cmri-gpu04`). Precedence:
  `CMRI_GPU_NODELIST` > `CMRI_GPU_EXCLUDE` > `CMRI_GPU_DEFAULT_NODE` >
  scheduler. Both arms and the verification driver source it, so they cannot
  drift apart. `auto|any|scheduler|none` hands the choice back to Slurm.
* **`tools/explain_baseline_mismatch.py`** — read-only forensic tool that
  explains *why* each protected file fails the integrity gate, fetching the
  upstream blob by its recorded SHA-1 from a local clone or `gh`, and
  classifying the difference (metadata / key-order / outputs / path-migration
  / **source-change**). It never writes the manifest or touches a protected
  file. Output: `reports/integrity/baseline_mismatch.json`.
* **`docs/13_INTEGRITY_BASELINE.md`** — the full investigation and a proposed
  safe resolution.
* 7 new node tests in `test_cmri_model_scripts.py`, all executing and passing
  locally: the default, both-arms agreement, explicit-override precedence, a
  property test that **no** override combination ever emits two node
  constraints, a guard that no new GPU script hard-codes
  `#SBATCH --nodelist`, and two for the driver's `--print-submit` (including
  the refusal of contradictory constraints, exit 2). Four further node
  assertions are in `tests/integration/test_v2_slurm_config.py`; that module
  errors on the missing `rdkit` here, so **those four have not executed
  locally** and must be confirmed in `heart_gpu`.

### Changed — GPU node default is now `cmri-gpu05`

* `cmri_model_arm_lib.sh` — the inline node block is replaced by the shared
  resolver; the matched-configuration fingerprint now records
  `gpu_node_default` and `gpu_node_resolved`, so a node override is visible to
  `--compare` and both arms agree by default.
* `verify_cmri_model_hpc.sh` — new `--submit` / `--print-submit`. **No
  `#SBATCH --nodelist` in the header, deliberately:** a static pin plus a
  command-line `--exclude` is how an unsatisfiable pair gets built, and Slurm
  answers that by leaving the job pending forever rather than failing. Node
  selection now lives in exactly one place.
* `config/heart_v2.yaml` — `lipid_04.nodelist` `cmri-gpu04` → `cmri-gpu05`,
  with `scripts/lipid_library/04_conformers_pool.sh` changed in lockstep (the
  profile is the single source of resource truth; a header mismatch fails
  `test_v2_slurm_config.py`).
* `scripts/check_h200_cuda.sbatch` — documented as deliberately **unpinned**:
  it is the node-health probe and must be able to target any node.
* Three test node assertions updated to the new default.
* Untouched on purpose: the protected General launchers and their CMRI_model
  wrappers (General pretraining is not rerun, and each wrapper must mirror its
  engine's `#SBATCH` block), and `continual_pilot_h200.sbatch` /
  `submit_heart_pilot.sh` (byte-identical to the authorised reference package).

### Recovered — `HEART_H200_gpu05_fix.zip`

Retrieved from `cmri4902/Heart_projectScripts` under authorised access
(`gh` authenticated as the repository owner). 12,553 bytes, sha256
`b63aefe3…`. The directory was empty in the Nov 25 snapshot, so this was an
open item.

Both files it contains — `continual_pilot_h200.sbatch` and
`submit_heart_pilot.sh` — are **byte-identical to this delivery**. The fix was
already present: `--exclude=cmri-gpu04`. Nothing missing, nothing obsolete,
nothing to integrate, and **no newer source file was overwritten.** What was
recovered is the knowledge that the historical fix was an *exclude*, not a
pin. `docs/01_RECONCILIATION_REPORT.md` §8.1.

### Investigated — the one integrity-baseline failure

Upstream blobs were fetched from the manifest's own `upstream_repo`
(`andypan0214/heart-molecular-pretraining` @ `73a5f9d`) and diffed. The cause
is now established exactly, and **neither file contains a code change**:

* `HEART_HPC_Validation.ipynb` — **all 50 cell sources byte-identical**. The
  whole difference is `kernelspec.display_name`, an expanded `language_info`,
  and per-cell JSON key order. Opened, not edited.
* `HEART_H200_checkpoint_best_embedding_evaluation.ipynb` — 1 of 31 cell
  sources differs, **in absolute HPC paths only** (the reason already recorded
  in its approved migration entry), plus the same Jupyter metadata and key
  ordering, plus two execution outputs in which the notebook's **own safety
  interlock refused to run** while H200 job `1013079` was still writing
  `checkpoint_best.pt`.

The mismatching bytes are identical in the pristine Nov 25 ZIP, the Jupyter
autosave inside it, and this delivery, so the divergence **predates this work**.

**Still not fixed, deliberately.** No hash was regenerated, no test skipped,
no protected file edited, and the integrity contract was not weakened — the
test still fails. A hash-pinned re-approval is *proposed* for CMRI in
`docs/13_INTEGRITY_BASELINE.md` §6.

A useful by-product: the preserved cell A1 output establishes the HPC
interpreter as **Python 3.11.18** and independently corroborates every pinned
dependency version. The handoff had listed that as "to be verified on HPC".

### Tests

Both suites were re-run in full after these changes. Consolidated:
**306 passed, 1 failed (the explained pre-existing integrity failure),
9 skipped, 76 environment errors** — validation **148 / 0 / 3 / 0**
(unchanged), model side **158 / 1 / 6 / 76**. *(Superseded by the
2026-12-01 pass: 357 / 1 / 10 / 76.)*

All 76 errors are `ModuleNotFoundError` for `torch` / `rdkit` / `unicore`,
absent on Windows by design, including the two `test_v2_slurm_config.py`
errors, which are missing `rdkit` and **not** the node change. The count rose
from 67 only because both suites are now run with
`--continue-on-collection-errors`, which counts the 9 unimportable modules as
9 module-level ERRORs alongside the 67 test-level ones; **no new error was
introduced**.

`bash -n`: **38 scripts, 0 failures**. Notebooks: **24 valid, 0 invalid** in
the delivery tree, plus 24 valid in the `publication/` output-stripped mirror.
Audits: naming **PASS** (0 failures, 0 advisories), repo **0 tracked
restricted artifacts / 4.2 MiB staged**, checkpoint **5 pass / 0 fail /
1 skipped** (`--static`). Sampler: arm B **5.000000%** exact, arm A 100%
virtual, **no general replay in either arm**. GPU resolver: default
`cmri-gpu05`, override honoured, contradiction refused with exit 2, and the
only hard-coded `#SBATCH --nodelist` in the tree is `lipid_04`'s, matching its
profile. Full detail: `docs/06_TEST_REPORT.md`.

---

## 2026-11-30 — scientific revision and CMRI_model deployment

Built from the Nov 25 source snapshot and the Nov 24 validation snapshot.
**Nothing was submitted, trained or pushed.** Full per-file detail:
`docs/02_CHANGED_FILES.md`.

### Added — training side

* `model/unimol/data/source_weighted_dataset.py` — source-weighted sampler
  with an exact integer per-group composition; `ConcatLMDBDataset` for fixed
  held-out splits.
* `model/unimol/tasks/unimol_contrastive_lipid_sources.py` — the task for both
  arms. Subclasses the continual task; registers no new model, arch or loss.
* `model/pretrain/scripts/continual_virtual_only.sh` — **arm A**,
  `CMRI_model-Ugi`, 100% virtual Ugi.
* `model/pretrain/scripts/continual_virtual_lnpdb.sh` — **arm B**,
  `CMRI_model-Ugi-LNPDB`, 95% / 5%.
* `model/pretrain/scripts/cmri_model_arm_lib.sh` — shared arm setup, plan,
  matched-configuration fingerprint, four pre-flights, two-confirmation gate.
* CMRI_model-named entry points: `pretrain_cmri_model.sh`,
  `pretrain_cmri_model-h200.sh`, `pretrain_cmri_model_smoke.sh`,
  `check_cmri_model_env.sh`, `continual_pretrain_cmri_model-h200.sh`,
  `bin/cmri_model` — each a wrapper that execs its historical engine with an
  identical `#SBATCH` block.
* `model/pretrain/tools/check_source_sampler.py`,
  `model/pretrain/tools/check_lnpdb_readiness.py`.
* **`model/pretrain/tools/verify_cmri_model_hpc.py` + `scripts/verify_cmri_model_hpc.sh`** —
  the nine HPC checks (versions, CUDA/GPU, Uni-Core registration, revised-source
  identity, the previously blocked tests, strict checkpoint load,
  forward/backward/optimizer smoke for both arms, realised group composition,
  consolidated report). Reports every failure and **modifies nothing**:
  installs, upgrades and reinstalls are absent, enforced by a test that parses
  the tool.
* Configurable GPU node selection (`CMRI_GPU_NODELIST` / `CMRI_GPU_EXCLUDE`)
  in both arms and the verification driver, defaulting to the scheduler.
* 71 model-side tests.

### Added — validation side

* `cmri_ntxent.py` — NumPy reference for the NT-Xent objective.
* `evaluate_contrastive_batch448.py` — **Task 3** frozen regrouped evaluation.
* `atom_reconstruction_averages.py` — **Task 2** three averages.
* `figure1_revision.py` + `cmri_figure_style.py` + `update_figure_index.py` —
  **Task 4**.
* `cmri_source_config.py` — **Task 6** source resolution and registry
  preflight.
* `transfection_prediction.py` — **Task 5** (blocks cleanly without labels).
* `smoke_ntxent_h200_archive.py` — numerical smoke test on real embeddings.
* 146 validation tests; two new notebooks; the A/B notebook merged from
  `notebooks.zip` with its executed outputs intact.

### Added — delivery root

`.gitignore`, `config/cmri_model_paths.yaml`, `tools/cmri_model_paths.py`,
`tools/repo_audit.py`, `tools/naming_audit.py`,
`tools/verify_checkpoint_compatibility.py`, `tools/strip_notebook_outputs.py`,
`docs/`, `reports/`.

### Changed

* `continual_pretrain_heart-h200.sh` — additive hooks
  (`HEART_CONTINUAL_TASK`, `HEART_RUN_SUBDIR`, `HEART_VALID_SUBSET`,
  `HEART_SOURCE_ARGS`), the `runs/h200/CMRI_model` output root, and the task
  recorded in the stage marker. **Every default reproduces the historical
  command exactly.**
* `check_continual_registry.py` — additive `--task` / `--require-option`;
  defaults unchanged.
* Slurm job names → `cmri-model-*` in `config/heart_v2.yaml` and the matching
  script headers, changed in lockstep.
* Two tests updated for the intentional parameterisation and the job-name
  rename.

### Fixed

* **`KeyError: 'unimol_contrastive_pilot'`** — root cause found: the A/B
  notebook's silent fallback preferred the `-v2` **rollback** checkout, which
  predates the pilot task module. Replaced with explicit source resolution and
  a first-cell registry preflight. The original notebook and its traceback are
  preserved.
* Four defects caught by the new tests: a missing `connect_db` on
  `ConcatLMDBDataset` (would have crashed every multi-shard validation split);
  a Python precedence bug that would have made the entire Task 3 output fail
  to write; argument validation ordered after work in
  `transfection_prediction.py`; two label overlaps in the revised figure.

### Reported, not silently fixed

* **Pre-existing:** two protected notebooks no longer match the integrity
  baseline. The manifest was **not** regenerated — that would erase the
  evidence. Reported for CMRI review.
* **Pre-existing, newly exposed:** `lnpdb_build.sbatch` has no profile in
  `config/heart_v2.yaml`. Exempted by name with the reasoning recorded.
* `.bak` stage scripts carry `#SBATCH` blocks; the test scan was narrowed to
  submittable files and the files retained.

### Unchanged on purpose

The H200 checkpoint and its path, filename and run name; Uni-Core registry
ids; Python package and class names; historical pilot labels; the five
protected general-pretraining scripts and `heart_lib.sh`; the `heart_gpu`
environment; the `HEART_*` environment contract; historical HPC paths; and
every file under `summary_figures/`, `runs/`, `validation/evidence/`,
`validation/figures_for_slides/`, `validation/logs/`,
`validation/maintenance/` and `validation/slurm/`.

### Tests

299 passed, 1 failed (pre-existing), 9 skipped, 67 environment errors
(missing `torch`/`rdkit`/`unicore` on the laptop). 219 of the passing tests
are new. `bash -n`: 37 scripts, 0 failures. Notebooks: 24 valid, 0 invalid.
Details and the HPC re-run instructions: `docs/06_TEST_REPORT.md`.

> Numbers as measured at this pass. **Superseded**; the current figures are
> 357 passed / 1 / 10 / 76 (see the 2026-12-01 entry). Kept as the dated
> record.

### Open before production

0. **Run `scripts/verify_cmri_model_hpc.sh`** — login stage, then inside an
   allocation with `--lnpdb-splits`. It covers items 1-2 below and six more.
1. Run both suites in `heart_gpu` (resolves 67 errors and 3 skips).
2. `tools/verify_checkpoint_compatibility.py` **without** `--static`.
3. LNPDB readiness gates G1–G7 — **arm B is blocked until they pass**.
4. Reconcile against `cmri4902/Heart_projectScripts` and its four
   unreconciled ZIPs (needs authorised access).
5. Experimental transfection labels and the reserved 1,056-molecule identity
   list — **Task 5 is blocked without them**.
6. CMRI authorization, content clearance and a confirmed remote before any
   push.

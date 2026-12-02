# Local test report

> **v0.1.0-rc2 (2026-12-02):** see `docs/14_RC2_INTEGRATION_REPAIR.md` §8.
> In short: 23 + 2 + 15 targeted rc2 tests and the validation suite (112 passed,
> 2 skipped) ran on a CPU workstation against the exact HPC Uni-Core commit. The
> full pretrain suite was **stopped at 420/628** by instruction, so it is **not**
> reported as passed. Four failures in rc1-identical tests are listed there,
> unclassified until the HPC re-runs them. Runtime verification is now
> HPC-only (`scripts/cmri_rc2_hpc_verify.sh`). The sections below describe the
> rc1 delivery.

**Date:** 2026-12-01 (re-run after the FINAL-CONFIGURATION pass: General
replay derived from the LUMI-lab reference weights in both arms, on top of the
review-response pass)
**Host:** Windows 11, Python 3.11.7 (Anaconda), Git Bash
**Available:** numpy 1.26.4, pandas 2.1.4, scipy 1.11.4, scikit-learn 1.2.2,
matplotlib 3.8.0, lmdb 1.4.1, nbformat 5.9.2, PyYAML 6.0.1, pytest 7.4.0
**NOT available:** `torch`, `rdkit`, `unicore`, GPU, HPC filesystem

> **Everything below is a LOCAL SYNTHETIC test.** No HPC job ran, no GPU was
> used, no real 10K evaluation folder, LMDB, checkpoint or experimental label
> was read. Where a test could not run here it is reported as **SKIPPED** or
> **ERROR (environment)** — never as a pass. No claim in this delivery depends
> on a test that did not execute.

---

## 1. Totals

Re-run in full after the final-configuration pass. These numbers supersede the
previous run.

| Suite | Passed | Failed | Skipped | Error (env) |
|---|---|---|---|---|
| `validation/tests` | **148** | 0 | 3 | 0 |
| `model/pretrain/tests` | **234** | 1 (pre-existing, §3.1) | 7 | 76 |
| **Total** | **382** | **1** | **10** | **76** |

New tests written for this revision: **302** (148 validation + 154
model-side), all passing. The single failure is pre-existing and reproduces
on the untouched Nov 25 snapshot.

**The final-configuration pass added 25 executed tests** (model side 209 →
234): 8 for the replay derivation arithmetic and its refusals, 9 for the
per-arm composition and matched General schedule, and 8 for the launchers'
derivation, provenance recording and fail-closed behaviour (§2.15). Several
existing assertions were re-pointed from the superseded zero-replay design.

The review-response pass before it added 51 (158 → 209): 21 Slurm spool and
resource guard, 22 holdout and production-scale, 2 the 448 contract, 6
re-pointed node/wrapper assertions. A further **8 tests remain written but
NOT executed anywhere**: the real batch-iterator integration module needs
torch, unicore and rdkit (§4a) — it now also asserts the derived General
replay is present and matched between arms.

> **On the error count.** Both suites are run with
> `--continue-on-collection-errors`, so the 9 test modules that cannot even be
> imported here (`rdkit` / `torch` / `unicore`) are counted as 9 module-level
> ERRORs on top of the 67 test-level ones — hence 76, where the
> pre-corrective report said 67. **No new error was introduced**; the earlier
> run simply did not count the import failures. All 76 are
> `ModuleNotFoundError` for a dependency absent on Windows by design,
> including the two `test_v2_slurm_config.py` entries, which are missing
> `rdkit` and **not** the node change.

Supporting checks, all passing:

| Check | Result |
|---|---|
| `bash -n` on every shell script | **39 scripts, 0 failures** (+ `cmri_checkout.sh`; the `.inc` bootstrap fragment parses too) |
| notebook JSON validation (`nbformat.validate`) | **24 valid, 0 invalid** (delivery tree) + **24 valid, 0 invalid** (`publication/` output-stripped mirror) |
| revised Figure 1 renders (SVG + PNG) | **pass**, 110 `<text>` elements, no embedded raster |
| naming consistency audit (`--strict`) | **PASS**, 0 failures, 0 advisories |
| repository audit | **PASS**, 0 tracked restricted artifacts |
| checkpoint compatibility (`--static`) | **5 pass, 1 skipped** (strict load needs the HPC) |
| source sampler plan (arm A and arm B) | **PASS**, exact 5.000000% |
| LNPDB readiness gate on an unready fixture | **correctly BLOCKS**, exit 1 |
| HPC verification tool, login stage, on this host | **correctly reports** 3 FAIL / 2 SKIP / 1 WARN and repairs nothing, exit 1 |
| GPU node resolver, default | `--print-submit` → `sbatch --nodelist=cmri-gpu05 …`, reason printed |
| GPU node resolver, override | `CMRI_GPU_NODELIST=cmri-gpu07` → `--nodelist=cmri-gpu07`, default not applied |
| GPU node resolver, contradiction | nodelist + exclude of the same node → **refused, exit 2**, nothing submitted |
| no hard-coded `#SBATCH --nodelist` outside the one profiled stage | **1 occurrence**, `lipid_library/04_conformers_pool.sh`, matching `config/heart_v2.yaml` `lipid_04.nodelist: cmri-gpu05` |

Raw output: `reports/local_test_run/`.

---

## 2. What the new tests establish

### 2.1 Task 1 — the contrastive objective (`test_cmri_ntxent.py`, 33 passed, 1 skipped)

* The NumPy reference agrees with an **independent naive implementation** that
  shares no code path, to `rel=1e-11` at B = 2, 3, 8, 32, 64.
* A **closed form** (orthogonal negatives, perfect positives) is reproduced to
  `abs=1e-12`, pinning temperature, the `1/(2B)` normalisation and the `2B−2`
  negative count at once.
* 894 negatives at B = 448, 14 at B = 8; NT-Xent increases monotonically with
  group size.
* Numerically stable at `1/T = 10` where a naive `exp()` overflows.
* **SKIPPED:** the cross-check against the original `nn.CrossEntropyLoss`
  criterion. The test is written and runs automatically wherever torch exists
  — **run it on the HPC inside `heart_gpu` to complete the Task 1 audit.**

### 2.2 Task 2 — three atom averages (`test_atom_reconstruction_averages.py`, 32 passed)

Micro matches the recorded original number; the all-element macro sits far
below it because rare atoms are kept; the frequent subset is chosen by
**training support only** and frozen; zero-support classes are `unavailable`,
never 0% or 100%; an element frequent in training but absent from validation
is **flagged**; special tokens excluded by a documented rule with the micro
average reported both ways; baselines come from **training** labels under each
scheme; the 20/100/500/1000 sensitivity table reports the excluded elements; a
corrupted `accuracy` column is reported and the recomputed value used instead.

### 2.3 Task 3 — batch-448 frozen evaluation (`test_evaluate_contrastive_batch448.py`, 30 passed)

22 full groups of 448 + a **separate** 144 remainder at n = 10,000, with the
remainder provably excluded from the primary mean; the recorded batch-8 loss
reproduced from the stored arrays (max |diff| < 1e-6 on fixtures); group-8 and
group-448 reported side by side with the negative counts; both negative
definitions present and different; **input folders byte-identical afterwards**
(verified by hashing the whole tree before and after).

Refusals, each individually tested: missing required file, unreadable `.npy`,
NaN row, zero-norm row, truncated array, non-`complete` status, changed
checkpoint/manifest hash, unpaired `molecule_diagnostics` rows, gapped batch
table, wrong embedding dimension, wrong record count. Each **BLOCKS** and
emits an **inference-only recovery command** that writes to a new directory
and submits nothing.

### 2.4 Task 4 — revised Figure 1 (`test_figure1_revision.py`, 14 passed)

Renders end to end; SVG keeps **editable `<text>`** with no embedded raster and
no glyph paths; `svg.fonttype='none'` and the font actually used recorded
(Arial on this host); panel a carries all three averages with baselines; panel
d keeps every element including zero-support ones, ordered by support; panel f
keeps the group sizes apart and names the negative counts; **a missing input
makes the panel say so rather than invent data**.

A synthetic demonstration render is in
`reports/local_test_run/figure1_revision_SYNTHETIC_DEMO/`, titled
*"SYNTHETIC DEMO — layout and labelling only, NOT a result"*. It shows layout
and labelling only.

### 2.5 Task 5 — transfection prediction (`test_transfection_prediction.py`, 23 passed, 2 skipped)

With no labels the script **BLOCKS** and writes no result file; the blocked
report explicitly refuses structure tables as a label source; group-aware
splits keep every replicate of an identity in one fold; Ridge alpha and
preprocessing are chosen inside the training fold; reserved identities are
excluded from training **and** tuning and gate the clean-holdout claim;
comparable groups are reported and **not pooled**; a too-small group blocks;
missing rdkit **skips** the chemistry baselines with a reason rather than
dropping them silently.

The 2 skips are the rdkit-dependent Morgan/descriptor paths.

### 2.6 Task 6 — source resolution (`test_cmri_source_config.py`, 16 passed)

No checkout, a missing checkout or an incomplete tree all **raise** instead of
guessing; the `-v2` rollback checkout is refused by default with the audit's
reason; the rollback fixture really lacks the pilot task module (the exact
historical cause); the required task names are read from each **checkpoint**;
an already-imported `unimol` from a different checkout is detected.

### 2.7 Tasks 7 & 8 — sampler and launchers (71 passed)

`test_cmri_model_sampler.py` (28): 22-or-23 LNPDB per 448 and never 0 or 24;
exactly 4,480,000 presentations over 200,000 groups, **counted not derived**;
distinct records within every group; the draw depends only on
(seed, source, global group index) and not on access order; `set_epoch`
continues the schedule instead of replaying it, and the fraction stays exact
across epoch boundaries; a pool too small for one group is **refused** with
"do not silently lower the fraction"; LUMI-style weights that do not sum to 1
are refused with a message saying why; 3D-prefix truncation never exposes a
planar 2D slot; the LMDB handle LRU is respected and no handle survives
pickling.

`test_cmri_model_scripts.py` (43): every shell script parses; the engine
launcher's **defaults are byte-for-byte the historical behaviour**; each
CMRI_model wrapper execs its historical engine with an **identical `#SBATCH`
resource block** (only the job name differs); the protected launchers keep
their historical job names; arm A refuses LNPDB; arm B requires it and stops
at the readiness gate; `--submit` needs two independent confirmations; and the
two arms' fingerprints **differ only in the nine expected lines**. GPU node
selection is configurable and the printed sbatch command is rendered from the
real command array, so it cannot drift from what would be submitted. The HPC
verification tool is checked to pin the established environment versions and,
by parsing its own source, to contain no call that references an installer.

### 2.8 Real-data numerical smoke test

`validation/scripts/smoke_ntxent_h200_archive.py` on the **real** H200
projector embeddings (192 and 8 molecules): view norms 1.000000, all finite,
and NT-Xent **linear in the negative count to 1.78%** across a 27-fold range.
This reproduces the brief's ~0.0009 batch-8 figure (0.000772 here) on real
model output. See `docs/03_TASK1_H200_GENERAL_AUDIT.md` §3.2.

**Not** a batch-448 or 10K result, and never used as one.

### 2.9 Task 11 — GPU node policy (`test_cmri_model_scripts.py`, 7 new tests passed)

`cmri-gpu05` is the default for every new GPU-dependent path, resolved in one
place (`scripts/cmri_gpu_node.sh`) so the two production arms, the HPC
verification driver and `lipid_04` cannot drift apart. The 7 tests that
execute locally:

| Test | What it pins |
|---|---|
| `test_node_selection_defaults_to_cmri_gpu05` | the default itself |
| `test_both_arms_resolve_to_the_same_default_node` | arm A and arm B agree — a node difference would confound the comparison |
| `test_an_explicit_nodelist_overrides_the_default` | overrides are preserved, not hard-wired away |
| `test_no_sbatch_command_ever_carries_both_node_constraints` | property test over every override combination: **never** two node constraints |
| `test_the_shared_resolver_is_the_only_place_a_default_node_is_written` | guard against a new script re-introducing a hard-coded `#SBATCH --nodelist` |
| `test_the_verification_driver_resolves_the_default_node_without_submitting` | `--print-submit` prints and submits nothing |
| `test_the_verification_driver_refuses_an_unsatisfiable_node_request` | a contradiction exits non-zero instead of parking the job as pending forever |

Four further node assertions live in
`tests/integration/test_v2_slurm_config.py` (the `lipid_04` profile and its
script header must agree on `cmri-gpu05`). **Those four do not execute on this
host** — that module errors on the missing `rdkit`. They are counted in the 76
environment errors, not in the 158 passes, and must be confirmed in
`heart_gpu`.

Both production arms keep every configuration fact fixed across the
comparison: the same original H200 General checkpoint, batch 448, 200,000
optimizer updates, no General replay, and now the same GPU node.

### 2.10 Task 13 — the integrity forensic tool

`tools/explain_baseline_mismatch.py` is read-only by construction and was
exercised against the real upstream blobs at `73a5f9d`. It classifies each
mismatch and **never** writes the manifest or touches a protected file. The
integrity test still fails, by design — see §3.1.

### 2.11 Review response - Slurm spool execution (P0, `test_cmri_slurm_spool.py`, 21 passed)

**The defect.** `sbatch` does not execute the file it is handed: it copies the
script into the Slurm spool directory and runs that copy. Inside the job
`$(dirname "${BASH_SOURCE[0]}")` is therefore `/var/spool/slurmd/jobNNNN`, not
the checkout, and every sibling resolved that way is absent. Both
`continual_pretrain_cmri_model-h200.sh` and `verify_cmri_model_hpc.sh` died
with exit 1 **after the allocation had been granted**. Reproduced here before
fixing; the audit found the same pattern in four more wrappers.

**The fix.** `scripts/cmri_checkout.sh`, which reuses the historical engine's
Slurm-aware resolution (`heart_find_repo()` in `heart_lib.sh`: the same
`scontrol show job | sed -n 's/^ *Command=//p'` parse, the same
validate-before-accepting rule). Precedence `CMRI_MODEL_REPO` > `HEART_REPO` >
`scontrol Command=` > the script's own path, with every candidate required to
look like a checkout (`model/unimol` + `model/pretrain/{scripts,tools}` +
`heart_lib.sh`) before it is used.

How the tests work: the **real** wrappers are copied into a temporary
directory standing in for the spool, `SLURM_JOB_ID` is set, `scontrol` is a
mock that reports the submitted path (with a trailing argument, so the parser
is exercised), `PATH` is reduced to the mock plus bash so no real Slurm
command can be reached, and the engines are stubs that print the path they
were reached at. **No job is submitted and no training can start.**

| Test | What it pins |
|---|---|
| `test_spooled_wrapper_reaches_the_engine_in_the_real_checkout` | all 4 delegating wrappers, run from the spool dir, reach the engine in the checkout |
| `test_spooled_verifier_reaches_its_python_tool` | the verifier finds `tools/verify_cmri_model_hpc.py` |
| `test_checkout_is_found_from_the_submitted_path_not_the_spooled_copy` | resolution comes from the Slurm record |
| `test_explicit_repo_override_works_without_scontrol` | a cluster whose job cannot run `scontrol` still has a route |
| `test_unresolvable_checkout_fails_with_an_actionable_message` | it fails loudly naming `CMRI_MODEL_REPO`, instead of guessing |
| `test_an_invalid_explicit_override_is_fatal_not_a_silent_fallback` | an operator who names a tree gets an error, never a different tree |
| `test_a_stale_heart_repo_cannot_redirect_the_job` | a leftover `HEART_REPO` cannot silently redirect a run |
| `test_scontrol_command_with_arguments_is_parsed_to_the_path_alone` | `Command=/path/s.sh arg1` yields the path |
| `test_direct_execution_from_the_checkout_still_works` | the non-Slurm path is unaffected |
| `test_every_spoolable_script_carries_the_canonical_bootstrap` | the shared block cannot drift between copies |
| `test_no_cmri_script_resolves_a_sibling_from_bash_source_any_more` | a new wrapper written the old way fails |
| `test_the_resolver_reports_its_provenance` | `cmri_checkout.sh --print` for diagnosing a mis-resolved job |

### 2.12 Review response - the heart_v2 resource guard (P0, same module)

**The defect.** The engine runs `python -m heart_v2.guard --profile continual`,
which refuses any job carrying no `HEART_V2_PROFILE` unless
`HEART_V2_ALLOW_DIRECT=1`. The arms submit through `sbatch` directly, so they
were refused on arrival. Reproduced: exit 1, *"this job was not submitted by
bin/heart"*.

**The fix, and why not `bin/heart`.** `bin/heart continual --submit` is the
validated submission path and would have been first choice, but it is not
parameterisable for two arms: it derives the run name and output root from
`config/heart_v2.yaml`, applies `_fixed_checks()` tying `continual.*` to the
LUMI hard-codes, submits the engine rather than the arm wrapper, and passes
none of the arm env. So the arms reuse the profile **mechanism** instead of its
submitter: they export `HEART_V2_PROFILE=continual` and
`HEART_V2_CONFIG_SHA=<hash at submit time>`, exactly what `bin/heart` exports.

This is **strictly stronger** than `HEART_V2_ALLOW_DIRECT=1`:

| | `ALLOW_DIRECT=1` | what the arms now do |
|---|---|---|
| CPUs / memory / partition / GPU count / GPU type / node pin | checked | checked |
| profile identity vs the engine's `--profile` | not checked | **checked** |
| configuration drift between submit and job start | **skipped** | **checked, fails closed** |

Verified against the real guard under a simulated valid allocation: it passes;
and it still refuses wrong CPUs, wrong memory, wrong partition, wrong GPU
count, a missing GPU, and a stale config hash. `cmri_v2_config_sha()` fails
closed - if the hash cannot be computed the arm refuses to submit rather than
falling back to the weaker escape. A test asserts no new script sets
`HEART_V2_ALLOW_DIRECT`, `SKIP_GUARD` or `--no-guard`.

### 2.13 Review response - holdout safeguards (P1, `test_cmri_holdout_and_scale.py`, 22 passed)

`tools/check_experimental_holdout.py` answers one question: do any of the
reserved ~1,056 experimental identities appear in the virtual Ugi or LNPDB
**training** LMDBs? Matching is on canonical SMILES (rdkit), and records and
identities are counted separately, because one identity can occupy several
records.

The behaviour the tests exist for is the refusal: with no reserved list the
tool exits **3 UNRESOLVED**, prints *"This is NOT a clean holdout"*, and writes
a receipt whose `status` is `UNRESOLVED`. Without rdkit it reports
**DEGRADED**, because a different valid SMILES spelling of a reserved molecule
would be missed. Neither state can be mistaken for a clean holdout.

**The list is not available in this delivery, so the holdout is UNRESOLVED and
no leakage-free experimental holdout is claimed.**

A bug this testing found: a single-column reserved list had its header row
(`smiles`) parsed as a molecule, inflating the identity count by one and
comparing a non-molecule against the datasets. Fixed, with a test.

`--verify-arm-a-eval` checks structurally that arm A can be *evaluated* on
held-out LNPDB without LNPDB entering its training sampler: training is built
from `SourceWeightedLMDBDataset`, validation from `ConcatLMDBDataset` fixed
manifests, and the two are separate code paths. (The first version of this
check mis-sliced the task source and reported a false positive; the task code
was correct.)

### 2.14 Review response - production-scale verification (P1, same module)

Check 7 keeps its cheap batch-8 diagnostic. New **check 9** runs one
forward + backward + optimizer step at the production group size **448** in the
production precision (`--fp16 --fp16-init-scale 4 --fp16-scale-window 256`,
copied from the launcher) and reports `peak_allocated_GiB`,
`peak_reserved_GiB`, `device_total_GiB` and `headroom_GiB`. Memory for the pair
representation grows with the square of the group, so a batch-8 pass says
nothing about 448.

An OOM is caught and reported with the measured peak, and the group size is
**never** reduced to make the check pass - 448 is the frozen contrastive
contract, and a smaller group changes the negatives per anchor and therefore
the objective. Tests assert there is no retry-at-half-batch fallback. Both
checks build their arm argv from one `arm_training_argv()`, and both pass the
validated 3D conformer policy (`--lipid-3d-view` / `--lnpdb-3d-view`), which
check 7 previously omitted. Without a GPU check 9 **skips**; it never reports
PASS on CPU.

### 2.15 Final configuration — General replay derived, not chosen (25 passed)

The superseding requirement: both arms replay General data, at a fraction
**derived** from LUMI-lab's reference data weights and the measured
training-eligible record counts.

`tests/test_cmri_model_sampler.py` (8 new, numpy only, runs anywhere):

| Test | What it pins |
|---|---|
| `test_the_reference_weights_reproduce_the_documented_replay_fraction` | the worked example: `floor(0.5 × 18,837,320) = 9,418,660`, `p_general = 0.38331705…`, 38.33% |
| `test_the_reference_weights_are_dataset_fractions_not_batch_percentages` | weight 0.5 does **not** mean 50% of the batch — equal datasets give 33.3% |
| `test_an_invalid_count_refuses_rather_than_defaulting` | zero, negative and missing counts all raise; there is no fallback value |
| `test_an_out_of_range_reference_weight_is_refused` | weights outside (0, 1] raise |
| `test_the_final_arm_compositions` | arm A `(p, 1−p, 0)`, arm B `(p, 0.95−p, 0.05)`, both summing to 1 |
| `test_general_replay_is_matched_group_by_group_not_just_cumulatively` | over 2,000 groups the General count is **identical** in both arms; arm A never gets an LNPDB slot; arm B is always 22 or 23 |
| `test_the_cumulative_budgets_match_the_final_configuration` | 89,600,000 presentations per arm, 4,480,000 LNPDB in arm B, identical cumulative General |
| `test_replay_plus_lnpdb_must_leave_room_for_the_virtual_library` | fails closed instead of shrinking a source to fit |

`tests/test_cmri_model_scripts.py` (8 new, runs the real launchers):

| Test | What it pins |
|---|---|
| `test_both_arms_derive_the_same_general_replay_fraction` | the shared baseline, from the launchers' own fingerprints |
| `test_the_replay_fraction_is_derived_not_hardcoded` | no `38.33`, `0.3833` or `0.383317` literal in any executable line of the three launchers |
| `test_a_different_library_size_changes_the_fraction` | halve the virtual library and the replay share rises — the derivation is live, not decorative |
| `test_the_fingerprint_records_the_counts_and_their_provenance` | counts, weights, selected counts and whether they were measured |
| `test_half_specified_record_counts_are_refused` | one measured count plus one assumed count is refused |
| `test_unmeasurable_counts_refuse_rather_than_default` | no counts and no LMDBs → the arm stops, and never prints a fraction |
| `test_general_replay_is_not_described_as_none_anywhere` | the superseded claim cannot come back |
| `test_the_arms_differ_only_in_the_lipid_stream` | the arms' virtual fractions differ by exactly 0.05; General is equal |

**A real finding this pass produced.** The schedule preflight's per-group bound
rejected the three-source mixture: it allowed every source ±1 molecule, but
the source that absorbs the rounding residual inherits the rounding of all the
others, so with three sources it can sit up to **2** molecules from target
(virtual: 253, 254 or 255 against a target of 253.874). The bound is now
`k − 1` for the absorber and 1 for each scheduled source. This is the exact
arithmetic bound, not a relaxation — the cumulative fractions are still
checked to 1e-6 and come out exact (5.000000% LNPDB, 38.331704% General).

**What is NOT verified here.** The record counts themselves. 18,837,320 and
15,152,801 are the historical figures from the configuration document; they
are unverified on the current HPC filesystem. Every local test supplies them
through the documented override, which the launcher labels **"NOT measured"**
in the fingerprint. Check 8 performs the real measurement on the cluster, and
until it runs **~38.33% is an expectation, not a result**.

---

## 3. Pre-existing failures (reproduced against the untouched snapshot first)

### 3.1 `test_protected_files_are_byte_identical_to_upstream` — **FAIL, not fixed**

Two protected notebooks no longer match their recorded git blob SHA-1:
`model/HEART_H200_checkpoint_best_embedding_evaluation.ipynb` and
`model/pretrain/notebooks/HEART_HPC_Validation.ipynb`.

**Confirmed pre-existing**: the same failure reproduces on the pristine ZIP
extraction, before any edit in this delivery.

**Deliberately not "fixed".** Regenerating the manifest would overwrite the
integrity baseline with whatever is on disk and erase the evidence that
something changed — the opposite of what the check is for. Reported for CMRI
review. Neither arm depends on these notebooks.

**Cause now established (Task 13), still not fixed.** The two files were
diffed against the real upstream blobs at commit `73a5f9d`.
**Neither contains a code change:**

* `HEART_HPC_Validation.ipynb` — **all 50 cell sources byte-identical.** The
  entire difference is `kernelspec.display_name`, an expanded `language_info`,
  and per-cell JSON key order. The notebook was opened, not edited.
* `HEART_H200_checkpoint_best_embedding_evaluation.ipynb` — 1 of 31 cell
  sources differs, **in absolute HPC paths only** (the already-approved path
  migration), plus the same Jupyter metadata and key ordering, plus two
  execution outputs in which the notebook's own safety interlock refused to
  run while H200 job `1013079` was still writing `checkpoint_best.pt`.

The mismatching bytes are identical in the pristine Nov 25 ZIP, in the Jupyter
autosave inside it, and in this delivery, so the divergence predates this
work. **No hash was regenerated, no test was skipped or relaxed, no protected
file was edited, and the integrity contract was not weakened — the test still
fails.** A hash-pinned re-approval is *proposed* for CMRI in
`docs/13_INTEGRITY_BASELINE.md` §6; applying it is a CMRI decision, not a
test fix.

A by-product: the preserved cell output establishes the HPC interpreter as
**Python 3.11.18** and independently corroborates torch 2.2.2+cu121 / CUDA
12.1, numpy 1.26.4 and rdkit 2024.09.6.

### 3.2 `test_no_other_lipid_or_continual_script_declares_resources` — **fixed in the test, two findings recorded**

Originally failed on `05_finalize.sh.bak`. Two separate issues were behind it:

1. **`.bak` files carry `#SBATCH` blocks.** A `.bak` cannot be submitted, so
   it is not a competing source of resource truth. The scan now covers `.sh`
   and `.sbatch`. **The `.bak` files are retained** — history is not deleted
   to make a test pass.
2. **`lnpdb_build.sbatch` has no profile in `config/heart_v2.yaml`** — exposed
   once the `.bak` noise was removed. For that one job the config is genuinely
   **not** the single source of resource truth. It predates the v2 config and
   is not one of the lipid stages the config owns. Giving it a profile means
   choosing and validating its resource values against a real run, which is a
   decision for CMRI, not a test fix. It is exempted **by name**, with the
   reasoning in the test body, so a newly added un-profiled launcher still
   fails. **Open item.**

---

## 4. What could NOT be tested here, and must be on the HPC

| # | Check | Why it could not run | Where it is covered |
|---|---|---|---|
| 1 | torch cross-check of the original NT-Xent criterion | no torch | `test_cmri_ntxent.py` runs it automatically in `heart_gpu` |
| 2 | strict state-dict load of the General checkpoint into all tasks | no checkpoint, no torch | `tools/verify_checkpoint_compatibility.py` (no `--static`) |
| 3 | Uni-Core task registration through `--user-dir ./unimol` | no unicore | `check_continual_registry.py --task …`; the launcher repeats it |
| 4 | realised per-batch composition from the REAL Uni-Core batch iterator | no LMDBs, no unicore | `check_source_sampler.py --batches 5` |
| 5 | batch-8 reproduction and batch-448 result on the REAL 10K arrays | arrays not in the archives | `evaluate_contrastive_batch448.py` |
| 6 | three atom averages on the REAL per-element CSVs | CSVs not in the archives | `atom_reconstruction_averages.py` |
| 7 | LNPDB readiness gates against the real receipts | no HPC filesystem | `check_lnpdb_readiness.py` |
| 8 | transfection prediction | **no verified experimental labels anywhere** | implementation + 23 tests ready; writes a BLOCKED report |
| 9 | Morgan / RDKit-descriptor baselines, activity cliffs, cluster splits | no rdkit | skipped with a reason; run in `heart_gpu` |
| 10 | 76 existing tests and test modules whose fixtures or imports need rdkit/torch/unicore (67 test-level + 9 module-level) | environment | re-run in `heart_gpu` |
| 11 | Reconciliation against `cmri4902/Heart_projectScripts` and its four unreconciled ZIPs | no authorised access | `docs/01_RECONCILIATION_REPORT.md` §8 |

### 4a. Written but never executed - be explicit about this

`tests/integration/test_cmri_arm_batch_composition.py` (8 tests) is the
review's P1-1 item: it verifies what the **real** Uni-Core batch iterator
delivers, through the registered task, the real dataset wrappers,
`get_batch_iterator` and the real collater - group size, the two aligned
views, 22/23 LNPDB per arm B group, zero LNPDB in arm A, the DERIVED General
replay present and matched between arms, epoch transitions that do not replay,
resume that continues the schedule, and records counted separately from
canonical identities.

It needs torch, unicore and rdkit, so it **skips on this host and has not run
anywhere**. It is written, syntactically valid and collected, and nothing
more. Treat its claims as unverified until the HPC run attaches the output;
check 5 executes exactly the modules that skip locally. The production
contract it cannot test locally (448, 22/23 at 5%, exactly 5.000000%) is
asserted separately in `test_cmri_model_sampler.py`, which runs anywhere.

Rows 1-4, 6, 7, 9 and 10 are all covered by the single HPC verification tool
added for exactly this purpose:

```bash
bash scripts/verify_cmri_model_hpc.sh --login          # checks 1, 3, 4, 5, 6, 8
bash scripts/verify_cmri_model_hpc.sh --print-submit   # show the command, submit nothing
bash scripts/verify_cmri_model_hpc.sh --submit         # all nine, default node cmri-gpu05
```

Do **not** add `--nodelist` by hand: node selection lives only in
`scripts/cmri_gpu_node.sh`, and a static pin combined with a command-line
`--exclude` is exactly how an unsatisfiable pair gets built — Slurm answers
that by leaving the job pending forever. Override with `CMRI_GPU_NODELIST`,
`CMRI_GPU_EXCLUDE` or `CMRI_GPU_NODELIST=auto` instead. Check 2 is the one
that tells you whether `cmri-gpu05` is *still* the healthy node.

It reports every failure and **modifies nothing** — it installs, upgrades and
reinstalls nothing, which a test enforces by parsing the tool and failing if
any call references an installer. See `docs/12_HPC_VERIFICATION.md`.

Commands for every row: `docs/08_HPC_EXECUTION.md`.

---

## 5. Bugs this testing found and fixed

Four real defects, all caught by tests written for this revision:

1. **`ConcatLMDBDataset` borrowed `_get_env` but not `connect_db`/`env_stats`** —
   every validation split would have crashed with `AttributeError` on the
   first record read of a multi-shard split. Found by
   `test_valid_split_is_a_plain_fixed_concatenation`.
2. **Python precedence bug** in `evaluate_contrastive_batch448.py`:
   `split_out / "groups_%d.csv" % n` parses as `(path) % n` and raises
   `TypeError`. The entire Task 3 output would have failed to write.
3. **Argument validation ordered after work** in `transfection_prediction.py`:
   a missing `--publication-column` surfaced as a confusing "no comparator
   features" blocker. Now validated first.
4. **Two label overlaps** in the revised Figure 1 (panel d zero-support
   annotations, panel f explanatory note over the data on a log axis).

---

## 6. Reproducing this report

```bash
cd <CMRI_model>/validation            && python -m pytest tests -q -rs --continue-on-collection-errors
cd <CMRI_model>/heart-molecular-pretraining/model/pretrain && python -m pytest tests -q -rs --continue-on-collection-errors
cd <CMRI_model>                       && python tools/naming_audit.py --strict
cd <CMRI_model>                       && python tools/repo_audit.py --strict
cd <CMRI_model>                       && python tools/verify_checkpoint_compatibility.py
cd <CMRI_model>/heart-molecular-pretraining/model \
  && python pretrain/tools/check_source_sampler.py --plan-only \
       --lnpdb-fraction 0.05 --lnpdb-identities 11571
cd <CMRI_model>                       && bash -n $(find . -name '*.sh' -o -name '*.sbatch')
```

In `heart_gpu` on CMRI the torch and rdkit skips disappear and the 76
environment errors resolve. **Re-run both suites there and attach that output
before any production submission.**

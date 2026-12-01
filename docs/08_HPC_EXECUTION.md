# Exact HPC execution instructions

Every command is **read-only or check-only** unless it says otherwise.
**Nothing here submits a training job without two explicit confirmations.**

```bash
DEPLOY=/home/ypan/heart_liver/model_train/CMRI_model     # new isolated root
SRC=$DEPLOY/heart-molecular-pretraining
VAL=$DEPLOY/validation
EVAL=/project/yli4/ypan/heart_evaluation/CMRI_model      # new eval outputs
RUNS=/project/yli4/ypan/runs/h200/CMRI_model             # new training outputs
```

---

## 0. Deploy (does not touch any existing directory)

```bash
mkdir -p $DEPLOY
# copy the delivered CMRI_model/ tree here (rsync, scp, or an approved git clone)
ls $DEPLOY       # expect: heart-molecular-pretraining/ validation/ docs/ tools/ config/

module load miniconda3/py311_24.1.2
source /mnt/software/miniconda3/py311_24.1.2/etc/profile.d/conda.sh
conda activate /home/ypan/.conda/envs/heart_gpu     # env name unchanged on purpose
export PYTHONNOUSERSITE=1
python -c "import sys; print(sys.executable)"
```

The old roots stay where they are and are treated as read-only.

## 1. Verify the path contract

```bash
cd $DEPLOY && python tools/cmri_model_paths.py --check
```

Expect every path to exist; `training_output_root` and
`evaluation_output_root` may not exist yet (created on first write).

## 1b. The nine HPC checks — run these first

Everything below depends on these passing. Full detail:
`docs/12_HPC_VERIFICATION.md`.

**Stage 1 — login node** (checks 1, 3, 4, 5, 6, 8; no GPU, no allocation):

```bash
cd $SRC/model/pretrain
bash scripts/verify_cmri_model_hpc.sh --login \
  --lnpdb-splits /project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json \
  --json-out $EVAL/receipts/hpc_verification_login.json
```

**Stage 2 — GPU verification on `cmri-gpu05`** (all ten checks, including the
production-scale batch-448 fp16 step). `--submit` applies the default node and
prints the exact `sbatch` command it runs:

```bash
cd $SRC/model/pretrain
mkdir -p /project/yli4/ypan/runs/h200/CMRI_model/slurm

# see the command without submitting anything
bash scripts/verify_cmri_model_hpc.sh --print-submit \
  --lnpdb-splits /project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json

# submit it (default node: cmri-gpu05)
bash scripts/verify_cmri_model_hpc.sh --submit \
  --lnpdb-splits /project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json \
  --json-out $EVAL/receipts/hpc_verification_gpu05.json
```

That is equivalent to `sbatch --nodelist=cmri-gpu05 scripts/verify_cmri_model_hpc.sh …`.

Pass the validated 3D conformer indices so checks 7 and 9 exercise the data
policy production uses, not a different one:

```bash
bash scripts/verify_cmri_model_hpc.sh --submit \
  --lnpdb-splits /project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json \
  --lipid-3d-view <validated virtual Ugi 3D index> \
  --lnpdb-3d-view <validated LNPDB 3D index> \
  --json-out $EVAL/receipts/hpc_verification_gpu05.json
```

**Check 9 is the one that can stop the run.** It performs one
forward/backward/optimizer step at the production group size 448 in the
production `--fp16` precision and reports peak GPU memory. If it reports
`oom: true`, **do not lower the group size** — 448 is the frozen contrastive
contract and a smaller group changes the objective. Report the peak figure to
CMRI. See `docs/12_HPC_VERIFICATION.md`.

**If a job cannot find its own checkout.** Under Slurm the running script is a
spooled copy, so it resolves the checkout from `scontrol show job`. On a
cluster where the job cannot run `scontrol`, name the tree explicitly:

```bash
export CMRI_MODEL_REPO=$SRC          # the heart-molecular-pretraining checkout
```

It is validated, not trusted: an invalid value is a hard error rather than a
silent fallback to another tree.

To test a different node, or to let the scheduler choose:

```bash
CMRI_GPU_NODELIST=cmri-gpu04 bash scripts/verify_cmri_model_hpc.sh --submit   # probe gpu04
CMRI_GPU_EXCLUDE=cmri-gpu04  bash scripts/verify_cmri_model_hpc.sh --submit   # anything but gpu04
CMRI_GPU_NODELIST=auto       bash scripts/verify_cmri_model_hpc.sh --submit   # scheduler picks
```

Interactively instead of via the batch queue:

```bash
srun --partition=gpu --gres=gpu:h200:1 --nodelist=cmri-gpu05 \
     --cpus-per-task=8 --mem=64G --time=02:00:00 --pty bash
cd $SRC/model/pretrain && bash scripts/verify_cmri_model_hpc.sh
```

**A SKIPPED check is not a pass.** Both stages must have run before any
production submission. The driver never installs, upgrades or reinstalls
anything: if a dependency version differs it reports and stops.

Separately, to re-establish the node picture directly:

```bash
sbatch --nodelist=cmri-gpu05 scripts/check_h200_cuda.sbatch
sbatch --nodelist=cmri-gpu04 scripts/check_h200_cuda.sbatch   # the historical failure
```

## 1c. Explain the baseline-integrity failure (optional, read-only)

```bash
cd $DEPLOY
python tools/explain_baseline_mismatch.py \
  --upstream-dir <a clone containing commit 73a5f9d> \
  --json-out $EVAL/receipts/baseline_mismatch.json
```

Exit 0 = every protected-file mismatch is explained and contains no code
change. Exit 1 = a real code change was found; do **not** approve it. This
tool never writes the manifest. See `docs/13_INTEGRITY_BASELINE.md`.

## 2. Verify checkpoint compatibility — DO THIS FIRST

```bash
cd $DEPLOY
python tools/verify_checkpoint_compatibility.py \
  --checkpoint /project/yli4/ypan/runs/h200/full/heart-h200-b448-v1/checkpoint_best.pt \
  --data /project/yli4/ypan/UniMolReference/ligand_data/ligands \
  --json-out $EVAL/receipts/checkpoint_compatibility.json
```

Expect **6 pass, 0 skipped**: registry identifiers unchanged, 48,144,227
parameters, 1,000,000 updates, strict state-dict load into **both**
`unimol_contrastive_continual` and `unimol_contrastive_lipid_sources`, and the
checkpoint sha256 unchanged afterwards. **A SKIPPED load is not a pass.**

## 3. Run both test suites here

```bash
cd $VAL                        && python -m pytest tests -q -rs
cd $SRC/model/pretrain         && python -m pytest tests -q -rs
```

The torch/rdkit skips and the 76 environment errors seen on the laptop should
disappear. Expect the one pre-existing baseline-integrity failure
(`docs/06_TEST_REPORT.md` §3.1). **Attach this output to the review.**

Two things to confirm specifically, because they cannot execute on Windows:

```bash
# the four lipid_04 / cmri-gpu05 node assertions (need rdkit)
cd $SRC/model/pretrain && python -m pytest tests/integration/test_v2_slurm_config.py -q -rs
# the torch cross-check that completes the Task 1 audit
cd $VAL && python -m pytest tests/test_cmri_ntxent.py -q -rs
```

Local baseline to compare against: **306 passed, 1 failed, 9 skipped, 76
environment errors.** A *new* failure here is a real finding; the errors
resolving is expected.

## 4. Task 2 — three atom averages (CPU, no inference)

```bash
cd $VAL
python scripts/atom_reconstruction_averages.py \
  --train      /project/yli4/ypan/heart_evaluation/general_audit_10k_v2/checkpoint_evaluation/train_10k_batch8 \
  --validation /project/yli4/ypan/heart_evaluation/general_audit_10k_v2/checkpoint_evaluation/full_10k_batch8 \
  --out $EVAL/general/atom_reconstruction --min-support 500
```

Prints micro / all-element macro / frequent-subset macro with baselines for
both splits, plus flags. Writes `per_element_accuracy.csv` and
`sensitivity_min_support.csv`. Exit 1 means an input problem was found — read
`input_problems` before using the numbers.

## 5. Task 3 — batch-448 frozen regrouped evaluation (CPU, no inference)

Inventory first (fast, read-only):

```bash
python scripts/evaluate_contrastive_batch448.py \
  --eval-dir validation=/project/yli4/ypan/heart_evaluation/general_audit_10k_v2/checkpoint_evaluation/full_10k_batch8 \
  --eval-dir train=/project/yli4/ypan/heart_evaluation/general_audit_10k_v2/checkpoint_evaluation/train_10k_batch8 \
  --out $EVAL/general/contrastive_batch448 --inventory-only --expect-records 10000
```

Then the full run (drop `--inventory-only`). Expect per split: **22 full
groups of 448 (9,856 records) plus a separate 144 remainder**, and
`batch8_reproduced: true`.

* exit 0 = complete; exit 1 = the batch-8 reproduction exceeded tolerance, so
  **do not trust the 448 numbers**; exit 2 = blocked, read `inventory.json`
  for the inference-only recovery command.
* The historical batch-8 folders are **never** modified.

## 6. Task 4 — revised Figure 1

```bash
python scripts/figure1_revision.py \
  --atom-json   $EVAL/general/atom_reconstruction/atom_reconstruction_averages.json \
  --contrastive $EVAL/general/contrastive_batch448/CMRI_model-General/completion_report.json \
  --eval-dir    /project/yli4/ypan/heart_evaluation/general_audit_10k_v2/checkpoint_evaluation/full_10k_batch8 \
  --out-figures  $VAL/figures_for_slides/01_general_pretraining/pi_revision \
  --out-evidence $VAL/evidence/general/pi_revision
python scripts/update_figure_index.py --figures-root $VAL/figures_for_slides
```

Confirm `svg.fonttype=none` and `has_embedded_raster: False` in the printed
provenance. Or run
`validation/notebooks/figures/CMRI_Model_Figure1_PI_revision.ipynb`.

## 7. Task 6 — repaired A/B notebook

```bash
cd $VAL
python scripts/cmri_source_config.py --checkout $SRC \
  --unicore /home/ypan/heart_liver/model_train/third_party/Uni-Core \
  --checkpoint General=/project/yli4/ypan/runs/h200/full/heart-h200-b448-v1/checkpoint_best.pt \
  --checkpoint A=/project/yli4/ypan/heart_pilot_runs/continual/heart-pilot-a-pilot/checkpoint_1_5000.pt \
  --checkpoint B=/project/yli4/ypan/heart_pilot_runs/continual/heart-pilot-b-pilot/checkpoint_1_5000.pt
```

Expect `missing_tasks: []`. Then open
`validation/notebooks/lnpdb/CMRI_Model_AB_comparison_repaired.ipynb` on a GPU
kernel. **Never point it at `heart-molecular-pretraining-v2`** — that is the
original bug.

## 8. Task 7 — LNPDB readiness (read-only; required before arm B)

```bash
cd $SRC/model
python pretrain/tools/check_lnpdb_readiness.py \
  --splits /project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json \
  --priority2-summary $VAL/evidence/lnpdb/ugi_lnpdb_priority2_evidence/summary.json \
  --json-out $EVAL/receipts/lnpdb_readiness.json
```

Gates **G1–G7** must all pass. Take the **real** training identity count from
G7 and feed it to the sampler plan below. A failed gate is a blocker for
scientific review — **do not lower the 5% fraction.**

## 9. Task 8 — the two arms

Sampler arithmetic (no data access):

```bash
python pretrain/tools/check_source_sampler.py --plan-only \
  --group-size 448 --updates 200000 --lnpdb-fraction 0.05 \
  --lnpdb-identities <REAL COUNT FROM G7> --virtual-identities 15152801
```

Realised composition from the **real** loader:

```bash
python pretrain/tools/check_source_sampler.py \
  --group-size 448 --updates 200000 --lnpdb-fraction 0.05 \
  --lipid-splits /project/yli4/ypan/lipid_library/lmdb/splits.json \
  --lnpdb-splits /project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json \
  --batches 5
```

**Arm A — check only (the default):**

```bash
cd $SRC/model/pretrain
bash scripts/continual_virtual_only.sh
bash scripts/continual_virtual_only.sh --dry-run        # + login-node pre-flight
```

**Arm B — check only:**

```bash
CMRI_LNPDB_SPLITS=/project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json \
  bash scripts/continual_virtual_lnpdb.sh
```

Compare the matched configurations:

```bash
bash scripts/continual_virtual_only.sh --compare
CMRI_LNPDB_SPLITS=... bash scripts/continual_virtual_lnpdb.sh --compare
```

Only the arm, display name, run name, LNPDB fields, virtual fraction,
`save_dir` and valid subsets may differ.

### 200-update smoke runs — both arms, isolated output directories

Run these before any production submission. Each arm appends `-smoke` to its
run name, so the two land in **separate** run directories and neither can
touch a production one (the launcher refuses a production run name containing
`smoke`, and refuses to reuse a production directory for a smoke run).

```bash
mkdir -p $RUNS/slurm

# arm A — CMRI_model-Ugi (virtual Ugi + derived General replay, no LNPDB)
#   run dir: $RUNS/arms/CMRI_model-continual-ugi-smoke
CMRI_CONFIRM_SUBMIT=1 \
  bash scripts/continual_virtual_only.sh --smoke 200 --submit

# arm B — CMRI_model-Ugi-LNPDB (+ 5% LNPDB, taken from the virtual share)
#   run dir: $RUNS/arms/CMRI_model-continual-ugi-lnpdb-smoke
CMRI_LNPDB_SPLITS=/project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json \
CMRI_CONFIRM_SUBMIT=1 \
  bash scripts/continual_virtual_lnpdb.sh --smoke 200 --submit
```

Check afterwards, per arm:

```bash
cat $RUNS/arms/CMRI_model-continual-ugi-smoke/source_mixture_report.json
cat $RUNS/arms/CMRI_model-continual-ugi-lnpdb-smoke/source_mixture_report.json
```

Arm A's report must show **no LNPDB records at all**; arm B's must show 22 or
23 per group of 448. **Both must show the same derived General replay
fraction** and the same `general_records_counted` — that is the shared
baseline, and a difference invalidates the comparison.

**Production submission — only after CMRI approval.** Both arms default to
**`cmri-gpu05`**; the check run prints the exact paste-ready command, rendered
from the same array that would be submitted. Submit the two arms
**separately**:

```bash
# arm A — CMRI_model-Ugi : General p_general + virtual Ugi (1 - p_general)
CMRI_CONFIRM_SUBMIT=1 bash scripts/continual_virtual_only.sh --submit

# arm B — CMRI_model-Ugi-LNPDB : General p_general + virtual (0.95 - p_general) + 5% LNPDB
CMRI_LNPDB_SPLITS=/project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json \
CMRI_CONFIRM_SUBMIT=1 bash scripts/continual_virtual_lnpdb.sh --submit
```

**200,000 optimizer updates x 448 molecular presentations = 89,600,000
presentations per arm.** Each launcher re-derives `p_general` from the record
counts before submitting and writes it, the counts and their provenance into
`matched_configuration.txt`. Run `--compare` afterwards and confirm
`general_replay_fraction` and `general_records_counted` are **identical** in
the two arms.

Both commands need CMRI approval and a successful GPU verification first.

Resubmitting the same command resumes from `checkpoint_last.pt`.

To place an arm on a different node, or to let the scheduler choose, override
the default — **use one or the other, never both** (setting both is refused):

```bash
CMRI_GPU_NODELIST=cmri-gpu07 CMRI_CONFIRM_SUBMIT=1 bash scripts/continual_virtual_only.sh --submit
CMRI_GPU_EXCLUDE=cmri-gpu04  CMRI_CONFIRM_SUBMIT=1 bash scripts/continual_virtual_only.sh --submit
CMRI_GPU_NODELIST=auto       CMRI_CONFIRM_SUBMIT=1 bash scripts/continual_virtual_only.sh --submit
```

Keep both arms on the **same** node unless there is a reason not to: node is
part of the matched-configuration fingerprint, and `--compare` will flag a
difference. Check `--compare` after any override.

Monitor:

```bash
squeue -u $USER
tail -f $RUNS/arms/CMRI_model-continual-ugi/train-*.log
cat $RUNS/arms/CMRI_model-continual-ugi/source_mixture_report.json
```

Watch the **held-out** curves (`valid`, `valid_general`, `valid_lnpdb`), not
the training loss: arm B shows each of roughly 11.5k LNPDB identities about
387 times.

## 8a. Derive the General replay fraction — REQUIRED before either arm

Both arms replay General data at `p_general`, derived from LUMI-lab's
reference data weights and the **measured** training-eligible record counts.
It is never hardcoded and never defaulted, so this runs first:

```bash
cd $SRC/model/pretrain
python tools/check_source_sampler.py --derive-replay \
  --general-data /project/yli4/ypan/UniMolReference/ligand_data/ligands \
  --lipid-splits /project/yli4/ypan/lipid_library/lmdb/splits.json \
  --group-size 448 --updates 200000 --lnpdb-fraction 0.05 \
  --json-out $EVAL/receipts/general_replay_derivation.json
```

It prints the counts, the selected counts, `p_general` at full precision, both
arms' presentation fractions and the cumulative budgets, and **refuses** if the
two arms would not replay the same amount of General data.

The historical counts give ~38.33%. **Do not assume that figure**: it comes
from 18,837,320 general and 15,152,801 virtual records, which are historical
and unverified on this filesystem. Whatever this command reports is the
fraction that trains. Record the receipt — it is the provenance for the
matched comparison.

Check 8 of the verifier runs the same derivation, and the launchers run it
again at submission time, so the number cannot drift between preflight and
training. If the counts cannot be measured, the arms **refuse to start**.

## 9a. The reserved experimental holdout — run this before any claim

The downstream claim these arms exist to support is that continual
pretraining predicts experimental transfection better. That claim is void if
any reserved experimental lipid was seen during continual pretraining.

```bash
cd $SRC/model/pretrain
python tools/check_experimental_holdout.py \
  --reserved <the reserved experimental identity list> \
  --general-data /project/yli4/ypan/UniMolReference/ligand_data/ligands \
  --lipid-splits /project/yli4/ypan/lipid_library/lmdb/splits.json \
  --lnpdb-splits /project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json \
  --json-out $EVAL/receipts/experimental_holdout.json

# the separate structural question, no data needed
python tools/check_experimental_holdout.py --verify-arm-a-eval
```

Exit codes: **0** clean · **1** leakage found · **2** usage/IO error ·
**3 UNRESOLVED**.

`--general-data` is **not optional for a leakage claim**: both arms replay
General data, so the General training set is a pretraining source. An identity
the General checkpoint already saw is not an inductive test molecule, and
omitting this marks the audit DEGRADED.

**As delivered this returns 3.** The reserved ~1,056-identity list is not
available, so the tool refuses to report a clean holdout, and **no
leakage-free experimental holdout may be claimed** until the data owner
supplies the list and this is re-run inside `heart_gpu` (rdkit present — the
tool reports DEGRADED without it, because a different valid SMILES spelling
would be missed).

## 9b. Comparing the two arms afterwards

The arms' **training-time** validation subsets are not identical: arm A runs
`valid,valid_general`, arm B runs `valid,valid_general,valid_lnpdb`, because
arm A has no LNPDB dataset configured. `valid` and `valid_general` use the same
manifests and are directly comparable; arm B's `valid_lnpdb` has no arm A
counterpart and must never be presented as a two-arm comparison.

The head-to-head comparison is made **after training**, by evaluating both
finished checkpoints on one identical set of fixed manifests — General,
virtual Ugi held-out, and held-out LNPDB **including for arm A**. Evaluating
arm A on held-out LNPDB does not put LNPDB into its training sampler:
evaluation loads a fixed `ConcatLMDBDataset` manifest and never reaches
`SourceWeightedLMDBDataset`. Arm A meeting held-out LNPDB for the first time at
evaluation is the point — it is the zero-shot baseline arm B must beat.
`docs/04_CONTINUAL_ARMS_DESIGN.md` §6a.

## 10. Before any Git publication

```bash
cd $DEPLOY
python tools/repo_audit.py --strict --json-out reports/repo_audit.json
python tools/naming_audit.py --strict
python tools/strip_notebook_outputs.py --verify
```

Nothing is pushed without CMRI authorisation. See `.gitignore` and
`docs/CMRI_MODEL_NAMING_AUDIT.md`.

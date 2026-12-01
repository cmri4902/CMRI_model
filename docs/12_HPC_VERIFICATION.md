# HPC verification — the ten checks

**Run this before anything else on the HPC.** It performs the checks that
cannot run off the cluster and that the local test report lists as blocked.

**It reports; it never repairs.** It installs nothing, upgrades nothing,
reinstalls nothing, writes nothing into the `heart_gpu` environment, modifies
no checkpoint or dataset, and submits no job. A version difference is a
finding for a human, not a trigger to change the environment. This is
enforced by a test that parses the tool and fails if any call references an
installer.

```
scripts/verify_cmri_model_hpc.sh       the driver (module load, conda, sbatch header)
tools/verify_cmri_model_hpc.py         the ten checks
```

---

## The established environment it verifies against

| | Expected |
|---|---|
| conda env | `heart_gpu` at `/home/ypan/.conda/envs/heart_gpu` |
| python | `/home/ypan/.conda/envs/heart_gpu/bin/python` (exact version verified on the host) |
| torch | `2.2.2+cu121`, CUDA build `12.1` |
| numpy | `1.26.4` |
| rdkit | `2024.09.6` |
| Uni-Core | `0.0.1`, commit `ace6fae1c8479a9751f2bb1e1d6e4047427bc134` |
| Uni-Core source | `/home/ypan/heart_liver/model_train/third_party/Uni-Core/` |
| GPU | NVIDIA H200 NVL |

A mismatch is a **warning** by default; `--strict-pins` makes it a failure.
Either way nothing is changed. **Do not upgrade or reinstall this environment
to satisfy a check.**

## The checks

| # | What | Needs a GPU? |
|---|---|---|
| 1 | Python and dependency versions against the pins above | no |
| 2 | CUDA availability, GPU allocation, a real fp16 matmul on the device | **yes** |
| 3 | Uni-Core import, pinned commit, and task/model/arch/loss registration | no |
| 4 | the REVISED CMRI_model source is what Python imports, not an older tree | no |
| 5 | the test modules that were blocked locally by missing torch/rdkit/unicore | no |
| 6 | strict state-dict load of the H200 checkpoint into both continual tasks | no |
| 7 | forward + backward + optimizer step for **both** arms | **yes** |
| 8 | realised contrastive group composition and the 5% LNPDB sampling | no |
| 9 | **production-scale step at batch 448**: fp16 as production runs it, both arms, peak GPU memory and OOM reported | **yes** |
| 10 | one consolidated report; the exit code reflects the worst outcome |  |

Check 4 is the Task 6 failure class made into a gate: it confirms `unimol`
resolves inside the revised checkout, that the markers distinguishing it from
the `-v2` rollback tree are present, and it warns about any other importable
`unimol` on `sys.path`.

Check 7 loads the checkpoint, runs one forward, one backward and one optimizer
step per arm, and asserts the loss is finite, the collater produced `2 × B`
rows (two views), gradients reached the parameters, the gradient norm is
finite and the weights actually moved. Nothing is saved.

Check 8 runs the schedule arithmetic always, and the **realised** composition
from the real loader when both splits are supplied. The arithmetic alone is
necessary but not sufficient — the exact composition only reaches the model if
mini-batch *k* is index range `[k·448, (k+1)·448)`.

## Running it

```bash
cd /home/ypan/heart_liver/model_train/CMRI_model/heart-molecular-pretraining/model/pretrain

# 1) login node: checks 1, 3, 4, 5, 6, 8
bash scripts/verify_cmri_model_hpc.sh --login

# 2) inside an allocation: all nine
sbatch scripts/verify_cmri_model_hpc.sh
#    or interactively
srun --partition=gpu --gres=gpu:h200:1 --cpus-per-task=8 --mem=64G \
     --time=02:00:00 --pty bash
bash scripts/verify_cmri_model_hpc.sh
```

With LNPDB available — **required before arm B**:

```bash
sbatch scripts/verify_cmri_model_hpc.sh \
  --lnpdb-splits /project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json
```

Useful flags: `--strict-pins`, `--skip 5` (the suites take the longest),
`--smoke-batch-size 448` (the production group size, needs the memory),
`--json-out PATH`.

### Exit codes

| | |
|---|---|
| 0 | everything checked passed |
| 1 | at least one check FAILED — read it; nothing was repaired |
| 2 | nothing could be checked; the environment is not usable from here |

**A SKIPPED check is not a pass.** Both stages must have run, with
`--lnpdb-splits`, before any production submission.

## GPU node selection — default `cmri-gpu05`

The H200 CUDA diagnostic **succeeded on `cmri-gpu05` and failed on
`cmri-gpu04`**, so **`cmri-gpu05` is the default node for all new CMRI_model
GPU work**. That is an observation from one point in time, not a permanent
property — node state changes with driver and firmware updates. **Recheck; do
not assume.** Check 2 runs the real fp16 matmul that failed historically and
records which node it ran on, so a current picture can be built up.

### One resolver, one default

Node selection lives in exactly one place, `scripts/cmri_gpu_node.sh`, which
both training arms and the verification driver source. The arms and the
verifier therefore cannot drift apart on node policy.

Precedence, highest first:

| | |
|---|---|
| `CMRI_GPU_NODELIST` | pin to these node(s); the default is not applied |
| `CMRI_GPU_EXCLUDE` | avoid these node(s); the default is **not** applied either |
| `CMRI_GPU_DEFAULT_NODE` | `cmri-gpu05` |
| none of the above | the scheduler chooses |

```bash
# default: cmri-gpu05
bash scripts/verify_cmri_model_hpc.sh --submit
bash scripts/continual_virtual_only.sh

# explicit overrides win
CMRI_GPU_NODELIST=cmri-gpu07 bash scripts/verify_cmri_model_hpc.sh --submit
CMRI_GPU_EXCLUDE=cmri-gpu04  bash scripts/continual_virtual_only.sh

# hand the choice back to the scheduler
CMRI_GPU_NODELIST=auto       bash scripts/continual_virtual_only.sh
CMRI_GPU_DEFAULT_NODE=       bash scripts/continual_virtual_only.sh

# see the sbatch command without submitting anything
bash scripts/verify_cmri_model_hpc.sh --print-submit
```

**Never two constraints at once.** Setting both `CMRI_GPU_NODELIST` and
`CMRI_GPU_EXCLUDE` is refused, and an exclude suppresses the default pin
rather than adding to it. The reason is specific: Slurm *accepts* a
contradictory pair such as `--nodelist=cmri-gpu05 --exclude=cmri-gpu05` and
then leaves the job **pending forever** instead of failing, which on a 2-day
training job is an expensive silent stall. A test
(`test_no_sbatch_command_ever_carries_both_node_constraints`) asserts the
property directly across every combination.

For the same reason the verification driver has **no `#SBATCH --nodelist`** in
its header: a static pin cannot be overridden by anything except an
`--exclude`, which is exactly the contradictory pair. The default is applied
by `--submit` instead. Submitting the script directly with `sbatch
scripts/verify_cmri_model_hpc.sh` still works and lets the scheduler choose;
the report records whichever node it landed on.

The resolved choice appears in the arms' matched-configuration fingerprint
(`gpu_node_default`, `gpu_node_resolved`) and in the printed sbatch command,
which is rendered from the actual command array, so what a reviewer reads
cannot drift from what would be submitted. Because both arms share one
default, node choice cannot silently become an uncontrolled difference
between them — a test asserts the two arms fingerprint identically.

### What else changed, and what deliberately did not

* **`lipid_04` in `config/heart_v2.yaml` now pins `cmri-gpu05`** (it pinned
  `cmri-gpu04`). Its script header `04_conformers_pool.sh` changed in lockstep,
  as the profile is the single source of resource truth and a header mismatch
  fails `test_v2_slurm_config.py`. That stage is CPU-bound RDKit work that uses
  the H200 GRES only to select the high-core node, so the CUDA fault may never
  have affected it — but it shares the node pool with training, and one default
  is easier to reason about than two.
* **`scripts/check_h200_cuda.sbatch` stays unpinned.** It is the node-health
  *probe* — the job whose failure on `cmri-gpu04` established the default. It
  must be able to target any node: `sbatch --nodelist=cmri-gpu04
  scripts/check_h200_cuda.sbatch`.
* **The General pretraining launchers and their CMRI_model wrappers are
  untouched.** General pretraining is not rerun, and each wrapper must mirror
  its protected engine's `#SBATCH` block byte for byte.
* **`continual_pilot_h200.sbatch` and `submit_heart_pilot.sh` are untouched.**
  They are byte-identical to the authorised `HEART_H200_gpu05_fix` reference
  package and already carry `--exclude=cmri-gpu04`. See §"Recovered fix" below.

### Recovered: `HEART_H200_gpu05_fix.zip`

The directory was empty in the Nov 25 snapshot. The ZIP has since been
retrieved from `cmri4902/Heart_projectScripts` under authorised access
(sha256 `b63aefe3…c8b1`, 12,553 bytes) and compared. It contains two files:

| file | status |
|---|---|
| `continual_pilot_h200.sbatch` | **byte-identical** to this delivery |
| `submit_heart_pilot.sh` | **byte-identical** to this delivery |

**The fix was already present.** It is `--exclude=cmri-gpu04`, in the sbatch
header of the pilot script and on the `sbatch` command line of the submit
wrapper. Nothing was missing, nothing was obsolete, and nothing needed
integrating — no newer source file was overwritten. Full detail:
`docs/01_RECONCILIATION_REPORT.md` §8.

## When a check fails

Read the failure. The report names the specific problem and the environment is
untouched, so nothing has to be undone.

* **Check 1 version mismatch** — do not "fix" it by installing. Establish
  which environment is active and why it differs.
* **Check 2 fp16 failure** — try another node (`CMRI_GPU_NODELIST` /
  `CMRI_GPU_EXCLUDE`) and record which nodes currently work.
* **Check 4 wrong source** — check `PYTHONPATH`, any editable install of an
  older tree, and run from the model root. Restart the kernel or shell:
  Python caches imports.
* **Check 5** — one failure is expected and pre-existing
  (`test_protected_files_are_byte_identical_to_upstream`,
  `docs/06_TEST_REPORT.md` §3.1). **Any other failure is new.**
* **Check 6 strict load fails** — stop. Do not train from a checkpoint that
  does not load cleanly, and do not use `--allow-partial` to force it.
* **Check 7 or 8 fails** — stop and report. Do not adjust the 5% fraction or
  the training budget to make a check pass.

## Check 9 — production scale, and why check 7 is not enough

Check 7 is the cheap diagnostic: batch 8, a few seconds, catches wiring
mistakes. It cannot answer the question that decides whether the run survives
its first update — does a contrastive group of **448** molecules, 2 x 448 rows
of attention, fit in the H200 at fp16? The pair representation grows with the
square of the group, so a batch-8 pass tells you nothing about 448.

Check 9 therefore mirrors production exactly: `--fp16 --fp16-init-scale 4
--fp16-scale-window 256` (the launcher's own settings), the real model
configuration, the real augmentation pipeline, the real lipid data, and the
validated 3D conformer policy when `--lipid-3d-view` / `--lnpdb-3d-view` are
given. It reports:

| field | meaning |
|---|---|
| `peak_allocated_GiB` | peak tensor memory for one full step |
| `peak_reserved_GiB` | peak the allocator held from the driver |
| `device_total_GiB` / `headroom_GiB` | how close to the edge the run sits |
| `oom` | true if the step did not fit |

An OOM is **caught and reported** with the measured peak rather than surfacing
as a crash, and **448 is never reduced to make the check pass**: it is the
frozen contrastive contract, and a smaller group changes the number of
negatives per anchor and therefore the objective. Under 8% headroom is
reported as a failure too, because a longer sequence later in the run would
then OOM mid-training. If check 9 fails, raise it with CMRI — do not lower the
group size.

Check 9 **skips** without a GPU. It never reports PASS on CPU.

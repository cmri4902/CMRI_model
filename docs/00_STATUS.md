# Status — implementation vs results

The distinction this table draws is the important one: **code that is written
and tested** is not the same as **a number measured on the real data**. Every
scientific task below is implemented and tested; almost none of them has a
result yet, because results need the HPC.

Legend — **Impl.**: implementation complete and tested locally ·
**Result**: a number measured on the real data exists.

| # | Task | Impl. | Result | What is missing |
|---|---|---|---|---|
| 1 | General pretraining contrastive audit | ✅ | **partial** | Source audit, logging audit and the scaling demonstration are **done and conclusive** (no defect). The torch cross-check of the original criterion is written but **skipped locally**; historical per-component curves are **UNAVAILABLE** (Slurm logs not in the archives) |
| 2 | All-element and frequent-element macro averages | ✅ | ❌ | needs the real `atom_token_class_accuracy.csv` of both 10K splits |
| 3 | Full 10K batch-448 contrastive evaluation | ✅ | ❌ | needs the real `projected_view*.npy` arrays. **≈0.049 is an extrapolation from 192 molecules, not a result** |
| 4 | Figure 1 revision | ✅ | ❌ | renders correctly on synthetic input; the production figure needs the Task 2 and Task 3 outputs |
| 5 | Experimental transfection prediction | ✅ | ❌ | **no verified labels exist anywhere.** Writes a BLOCKED report and invents nothing |
| 6 | Activity cliff analysis | ✅ | ❌ | same labels; also needs rdkit (absent locally, present in `heart_gpu`) |
| 7 | A/B comparison notebook repair | ✅ | ❌ | root cause found and fixed; the matched evaluation needs the frozen triplets on the HPC |
| 8 | LNPDB production readiness | ✅ | ❌ | gates G1–G7 must run against the real receipts. **Arm B is blocked until they pass** |
| 9 | Two continual arms | ✅ | n/a | check-only by default; nothing submitted, by design |
| 10 | HPC verification (**ten** checks) | ✅ | ❌ | must be run on the cluster |
| 11 | GPU node default `cmri-gpu05` | ✅ | n/a | one shared resolver; both arms, the verifier and `lipid_04` use it. Whether gpu05 is *still* the healthy node is an HPC measurement (check 2) |
| 12 | `HEART_H200_gpu05_fix.zip` recovery | ✅ | ✅ | **done**: retrieved under authorised access, both files byte-identical to this tree — the fix was already present |
| 13 | Baseline-integrity failure diagnosis | ✅ | ✅ | **done**: cause established for both files against the real upstream blobs; no code change in either. Resolution needs a CMRI decision |
| 14 | Slurm spool resolution (review P0) | ✅ | ✅ | **done**: defect reproduced, fixed in one shared resolver, 21 tests run the real wrappers from a simulated spool dir. Nothing submitted |
| 15 | heart_v2 resource-guard contract (review P0) | ✅ | ✅ | **done**: reproduced (exit 1), fixed by exporting the profile contract. Verified against the real guard; strictly stronger than the direct-submission escape |
| 16 | Real batch-iterator composition (review P1) | ✅ | ❌ | **rc2: executed and passing on CPU against the pinned Uni-Core** (23 iterator tests + 2 real-trainer tests). The rc1 version failed on the HPC (11/11) behind four layered defects, now fixed (`docs/14`). Must still pass in `heart_gpu` (check 5) |
| 17 | Production-scale verification at 448 (review P1) | ✅ | ❌ | **done and tested**; the measurement itself needs the GPU. New check 9: fp16, peak memory, OOM reported, 448 never reduced |
| 18 | Reserved experimental holdout (review P1) | ✅ | **UNRESOLVED** | tool done and tested; **the reserved ~1,056 identity list is not available, so no leakage-free holdout is claimed.** Needs the data owner. Now also audits the **General replay source**, since both arms replay it |
| 19 | Final composition: derived General replay (final config) | ✅ | ❌ | **done and tested**: both arms replay General at `p_general` derived from the LUMI-lab reference weights and the measured record counts (~38.33% on the historical counts). Nothing hardcoded; fails closed. The **counts themselves must be measured on the HPC** — check 8 does it |

## What *is* measured

Three things, all on real data or real source:

1. **The H200 General configuration** — read out of the checkpoint's own
   recorded `args`: 1,000,000 updates, batch 448, loss 0.624, weights
   10/1/5/10, lr 1e-5, warmup 10,000, 15 layers / 512 dim / 64 heads,
   48,144,227 parameters. `docs/01_RECONCILIATION_REPORT.md` §4.
2. **NT-Xent is linear in the negative count** — measured on the real H200
   192-molecule projector embeddings: `loss/negatives` constant to **1.78%**
   across a 27-fold range. Group-8 = **0.000772**, reproducing the reported
   ~0.0009. `docs/03_TASK1_H200_GENERAL_AUDIT.md` §3.2.
3. **The sampler honours 5% exactly** — 22 or 23 per group of 448, exactly
   4,480,000 presentations over 200,000 groups (5.000000%), verified by
   counting. **Both arms replay General data** at the derived fraction, and
   the derived General schedule is identical in both arms group by group
   (171 or 172 per 448, 34,345,207 presentations each). The 5% LNPDB is taken
   from the virtual Ugi share, never from General.
4. **The `HEART_H200_gpu05_fix` package** — retrieved from
   `cmri4902/Heart_projectScripts` under authorised access (12,553 bytes,
   sha256 `b63aefe3…`). Both files it contains are **byte-identical** to this
   tree: the fix (`--exclude=cmri-gpu04`) was already present.
   `docs/01_RECONCILIATION_REPORT.md` §8.1.
5. **Why the two protected notebooks fail the integrity gate** — established
   by diffing against the real upstream blobs at commit `73a5f9d`. One differs
   in Jupyter-written metadata and nbformat key order only (all 50 cell
   sources identical); the other adds the already-approved HPC path migration,
   the same metadata, and two execution outputs. **Neither contains a code
   change.** `docs/13_INTEGRITY_BASELINE.md`.
6. **The HPC Python version is 3.11.18** — recovered from the execution record
   preserved inside one of those notebooks, which also independently
   corroborates torch 2.2.2+cu121 / CUDA 12.1, numpy 1.26.4 and rdkit
   2024.09.6. The handoff had this listed as "to be verified on HPC". Check 1
   should still confirm it against the live environment.

Everything else awaits execution.

## The audit verdict

**No scientific implementation defect was found in the contrastive
objective.** The ~0.0009 is a measurement-scale artefact of the batch-8
evaluation: an unweighted component at 14 negatives per anchor, compared
against a weighted total measured at 894. **No General retraining is
warranted, and none is performed.**

## Order of execution on the HPC

1. `bash scripts/verify_cmri_model_hpc.sh --login`, then
   `bash scripts/verify_cmri_model_hpc.sh --submit` (default node
   `cmri-gpu05`) — **ten** checks, including the new production-scale
   batch-448 fp16 step with peak-memory reporting
   (`docs/12_HPC_VERIFICATION.md`)
2. Task 2 and Task 3 — CPU, no inference (`docs/08_HPC_EXECUTION.md` §4–5)
3. Task 4 — the revised figure from those outputs
4. Task 7's readiness gates — **gate for arm B**
5. Task 6 — the repaired A/B notebook
6. Task 5 — only when labels and the reserved identity list exist
7. The two arms — smoke first, then production, only with CMRI approval

## Blockers not resolvable by execution

| Blocker | Needs |
|---|---|
| experimental transfection labels + the reserved 1,056-molecule identity list | the data owner. **Until the list arrives the experimental holdout is UNRESOLVED** — `tools/check_experimental_holdout.py` exits 3 and refuses to report a clean holdout |
| content reconciliation of the **three** remaining ZIPs (`HEART_LNPDB_scripts_ready`, `cmri_model_ab_comparison`, `heart_evaluation (1)`) and the repository's loose scripts | a scoped merge decision; access is available |
| two protected notebooks differ from the integrity baseline (pre-existing) | a CMRI decision — **cause now established**, see `docs/13_INTEGRITY_BASELINE.md` §6 for the proposed hash-pinned re-approval |
| `lnpdb_build.sbatch` has no Slurm profile (pre-existing) | a CMRI decision on its resource values |
| publication | CMRI authorization, content clearance, a confirmed remote |

Resolved since the previous delivery: `HEART_H200_gpu05_fix.zip` (recovered,
nothing missing) and the diagnosis of the integrity failure (complete, no code
change). Neither blocks production.

Resolved in the review-response pass: **both P0 deployment blockers.** The
arms and the verifier would have failed on arrival under Slurm — once on
spooled-script path resolution, once on the resource guard. Both are fixed and
pinned by tests. Of the P1 items, production-scale verification and the
holdout tool are implemented and tested; the batch-iterator integration test
is written but has not executed anywhere; and the experimental holdout itself
is **UNRESOLVED** for want of the reserved identity list.

## The final scientific configuration

Superseding the earlier zero-replay and fixed-30% requirements, both arms
follow the LUMI-lab three-stage framework and **replay General data**:

| Source | Arm A `CMRI_model-Ugi` | Arm B `CMRI_model-Ugi-LNPDB` |
|---|---:|---:|
| General | `p_general` (~38.33%) | `p_general` (~38.33%) |
| virtual Ugi | `1 - p_general` (~61.67%) | `0.95 - p_general` (~56.67%) |
| LNPDB | 0% | 5% |

`p_general = floor(0.5·N_general) / (floor(0.5·N_general) + N_virtual)`,
derived at preflight from the real training-eligible record counts — never
hardcoded. ~38.33% is what the *historical* counts give; the HPC counts are
unverified and must be measured. Both arms derive it from the same counts, so
General exposure matches group by group. `docs/04_CONTINUAL_ARMS_DESIGN.md` §2.

Unchanged: the same original H200 General checkpoint, batch 448, 200,000
updates, lr 2e-5, fp16, default node `cmri-gpu05`, 89,600,000 presentations
per arm, 4,480,000 LNPDB presentations in arm B.

## Regression status after the final-configuration pass

Both suites re-run in full: **382 passed, 1 failed, 10 skipped, 76 environment
errors** (validation 148/0/3/0, model 234/1/7/76). The final-configuration
pass added 25 passing tests on top of the review pass's 51; 8 more are written
but skip for want of torch/unicore/rdkit. The single failure is the
pre-existing integrity-baseline mismatch, now diagnosed and still failing on
purpose — and still the **same two notebooks**, so no protected General source
was touched by this pass. `bash -n` 39 scripts / 0 failures; 24 notebooks valid; naming,
repository and checkpoint (`--static`) audits pass; the sampler is exact; the
GPU resolver defaults to `cmri-gpu05`, honours overrides and refuses a
contradiction with exit 2. `docs/06_TEST_REPORT.md` carries the detail,
including the four `lipid_04` node assertions that cannot execute on Windows
and must be confirmed in `heart_gpu`.

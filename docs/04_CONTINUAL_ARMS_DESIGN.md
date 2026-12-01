# Tasks 7 & 8 — the two continual-pretraining arms

**Scientific question.** Can incorporating experimentally relevant lipid
structures from LNPDB into LUMI-lab-style continual pretraining improve
molecular representations, downstream transfection prediction, data efficiency
and generalization to unseen lipid structures?

This follows the LUMI-lab three-stage framework: (1) general molecular
pretraining, (2) lipid-domain continual pretraining **with General replay**,
(3) supervised fine-tuning on experimental delivery measurements. Stage 2 is
what these two arms are.

Two arms, same start, one difference — and that difference is in the **lipid
stream only**.

| | Arm A | Arm B |
|---|---|---|
| model display name | `CMRI_model-Ugi` | `CMRI_model-Ugi-LNPDB` |
| run name | `CMRI_model-continual-ugi` | `CMRI_model-continual-ugi-lnpdb` |
| entry point | `continual_virtual_only.sh` | `continual_virtual_lnpdb.sh` |
| **General replay** | **`p_general`** (~38.33%) | **`p_general`** (~38.33%) |
| virtual Ugi | `1 - p_general` (~61.67%) | `0.95 - p_general` (~56.67%) |
| LNPDB | **0%** | **5%** |

All three are fractions of **all molecular presentations**, not of the lipid
stream. The 5% LNPDB replaces **virtual** presentations only, so General
exposure is identical in both arms — group by group, not merely on average
(§2).

The arm names refer to the lipid-domain intervention. **Both arms retain
General replay**; neither is "virtual-only" in the sense of seeing no general
data.

Both initialise from the same protected H200 General checkpoint
(`CMRI_model-General`). Everything else — architecture, objective, loss
weights, optimizer, schedule, budget, seed, preprocessing, view policy,
checkpoint schedule, GPU node — is identical and is **verified**, not assumed
(§6).

**The one exception, stated plainly: the training-time validation subsets are
NOT identical.** Arm A runs `valid,valid_general`; arm B runs
`valid,valid_general,valid_lnpdb`, because arm A has no LNPDB data configured
and cannot evaluate a split it has no dataset for. The shared subsets use the
same fixed manifests, and the best-checkpoint metric (`valid`) is the same in
both arms, so checkpoint selection is comparable. But the two runs do not
compute the same set of validation numbers, and nothing in this delivery may
describe them as if they did. The head-to-head comparison is made **after
training**, by evaluating both finished checkpoints on one identical set of
fixed manifests — see §6a.

---

## 1. What "5%" means here, and what it does not

**5% of the MOLECULE PRESENTATIONS in every contrastive group.** At group size
448 that is 22 or 23 LNPDB molecules in every single group.

It is **not**:

* a LUMI per-epoch data weight. `--general-data-weight` / `--lipid-data-weight`
  in `unimol_contrastive_continual` subsample `int(len(dataset) · w)` records
  of *that dataset* per epoch; the realised mini-batch ratio is whatever
  `n_sampled_i / Σ n_sampled` happens to be. They cannot express a per-group
  fraction, and they reject a weight of 0, so they cannot express "no general
  replay" either.
* the historical pilot's "5% within the lipid stream". Pilot B put LNPDB at 5%
  of the **lipid** stream *on top of* General replay, sampled **with
  replacement**, so the realised per-batch LNPDB fraction was lower and
  molecules repeated.
* raw concatenation. The proposed counts give
  `11,571 / (15,152,801 + 11,571) = 0.0763%` — **less than one LNPDB molecule
  per 448-molecule group**, so most groups would contain none at all. That is
  why the fraction has to be imposed on the sampler.

### The integer schedule

`unimol/data/source_weighted_dataset.py`:

```
count_s(g) = floor((g+1) · G · f_s) − floor(g · G · f_s)
```

At `G = 448`, `f = 0.05` (`448 × 0.05 = 22.4`) this yields 22, 23, 22, 23, …
— **never 0, never 24** — and over 200,000 groups exactly **4,480,000**
presentations, which is **5.000000%**. Verified empirically, by counting
rather than by repeating the formula, in
`test_cumulative_fraction_is_exact_over_the_production_run`.

### Exposure

| source | identities | presentations | per identity |
|---|---|---|---|
| virtual Ugi | 15,152,801 (historical train count) | 85,120,000 | ~5.6 |
| LNPDB | 11,571 (Nov 18 **proposal**) | 4,480,000 | **~387.2** |

Reproduced by `check_source_sampler.py --plan-only`, matching the brief's
arithmetic exactly. **387 exposures of each of ~11.5k identities is a
memorisation risk.** Both arms therefore monitor a held-out LNPDB split
(`valid_lnpdb`) as well as virtual and general retention; watch that curve,
not the training loss. The 11,571 is a proposal — gate **G7** of
`check_lnpdb_readiness.py` reports the real post-QC count so the arithmetic is
recomputed from it.

### Replacement at a fixed budget

Arm B sees 4.48M LNPDB presentations **instead of** 4.48M virtual Ugi
presentations. It does **not** train longer than arm A. Same 200,000 updates,
same 89.6M presentations. Stated in the plan banner, in the mixture report and
in the arm scripts.

### Uniqueness

Within one group, each source draws **distinct record indexes** (sampling
without replacement), so no molecule is ever its own in-group negative.
Between groups, LNPDB necessarily repeats — 11.5k identities cannot fill 4.48M
slots otherwise. No record is ever physically duplicated: the LMDBs are
untouched and only an index mapping changes.

Distinct *records* are distinct *identities* only as far as the source
receipts state. The Ugi Priority-1 audit reports 0 exact duplicates and 0
cross-split overlap; the LNPDB prepared table is canonical-unique. The loader
does not re-canonicalise SMILES and says so in its exposure report.

### If the design cannot be honoured

If QC leaves fewer identities than a group needs, the loader **refuses to
start**, naming the shortfall:

> source 'lnpdb' must supply up to 23 DISTINCT molecules per group of 448 but
> holds only N records. … Report this blocker and request scientific review —
> do not silently lower the fraction.

The ratio is never auto-adjusted, the budget is never extended, and no other
source is substituted.

---

## 2. General replay, derived rather than chosen

Both arms replay General data. The share is **not a free parameter and not a
hardcoded percentage**: it is derived from LUMI-lab's reference data weights
and the record counts of the datasets actually on disk.

### Why the reference weights are not percentages

LUMI-lab's `data_weights` (General **0.5**, Virtual **1.0**) are per-source
*dataset sampling fractions*: weight `w_i` selects `floor(w_i * N_i)` records
of source `i` per epoch. They are not batch percentages. The share of the
presentation stream follows from the counts they select:

```
G_selected = floor(0.5 * N_general)
V_selected = floor(1.0 * N_virtual)
p_general  = G_selected / (G_selected + V_selected)
```

With the historical counts:

| Quantity | Historical count |
|---|---:|
| General training records | 18,837,320 |
| General distinct raw SMILES | 13,270,476 |
| Virtual Ugi training records | 15,152,801 |
| General selected (`floor(0.5 × N)`) | 9,418,660 |

`p_general = 9,418,660 / 24,571,461 = 0.38331705…`, i.e. **~38.33%**.

**That number is an expectation, not a constant.** These counts are historical
and unverified on the current HPC. The value that trains is the one derived at
preflight from the real training-eligible LMDBs:

```bash
python pretrain/tools/check_source_sampler.py --derive-replay \
    --general-data $HEART_DATA_PATH --lipid-splits <virtual splits.json>
```

Nothing in the launchers, the task or the config contains the literal
`38.33`, `0.3833` or `30%` — a test enforces that. If the virtual library is
later substituted (§9 of the final configuration), the fraction is
**recomputed**, not carried over.

### Applied exactly once

The reference weights are consumed only in this derivation. The resulting
presentation fractions go to `SourceWeightedLMDBDataset`, and the legacy
`--general-data-weight` / `--lipid-data-weight` path is **not** used as well;
doing both would apply the weights twice. The original
`merged_sampling_dataset` implementation is left untouched for historical
reproducibility.

The deterministic sampler matches the reference source proportions but is
**not** the same algorithm as LUMI-lab's per-epoch subset sampling: it imposes
an exact integer composition on every contrastive group rather than
subsampling each dataset once per epoch. The proportions agree; the mechanism
differs, and that distinction should be stated in any comparison.

### Matched group by group, not just on average

Source order matters, because the last source absorbs each group's integer
rounding residual. The order is **general, lnpdb, virtual**, so General and
LNPDB are scheduled exactly and the virtual library absorbs the rounding:

| source | per group of 448 | bound |
|---|---|---|
| general | 171 or 172 | ±1 |
| lnpdb (arm B) | 22 or 23 | ±1 |
| virtual (arm A) | 276 or 277 | ±1 |
| virtual (arm B) | 253, 254 or 255 | ±2 (absorbs both) |

Had General absorbed the residual instead, the arms would differ by ±1 General
molecule per group, because their LNPDB counts differ. With this order the
General count is **identical in both arms in every group**, which is what
makes General a shared baseline rather than an approximately shared one. The
virtual absorber's ±2 bound is a property of exact integer scheduling with
three sources, not slack: the cumulative fractions are still exact to 1e-6.

Over the planned run:

| | Arm A | Arm B |
|---|---:|---:|
| presentations | 89,600,000 | 89,600,000 |
| general | 34,345,207 | 34,345,207 |
| LNPDB | 0 | 4,480,000 |
| virtual Ugi | 55,254,793 | 50,774,793 |

### Fail closed

If the counts cannot be measured, the arm **refuses to start**. There is no
default and no fallback: a wrong replay fraction silently changes the
experiment. A preflight/testing override
(`CMRI_GENERAL_RECORDS`/`CMRI_VIRTUAL_RECORDS`) exists for fixtures and is
recorded in the fingerprint as **"NOT measured"**, so it can never be mistaken
for a measurement. Supplying only one of the two is refused.

The fingerprint records the counts, the weights, the selected counts, the
derived fraction at full precision and the data path, so a reviewer can
recompute it. `--compare` warns loudly if the two arms derived different
General fractions or used different counts.

### The historical pilots

The pilots **did** use General replay, with a different mechanism and a
different ratio. Their labels (`heart-pilot-a-pilot`, `heart-pilot-b-pilot`,
job name `heart-pilot`, task `unimol_contrastive_pilot`) are unchanged
everywhere in this delivery and are never relabelled as the new arms. Earlier
CMRI_model drafts specified **zero** General replay, and one specified a fixed
30%; both are **superseded** by the derivation above. Those earlier
configurations survive only as historical facts in the changelog.

Arm A still refuses `CMRI_LNPDB_SPLITS` outright, so LNPDB cannot leak into
it.

---

## 3. Why a new task rather than a new flag

`unimol_contrastive_lipid_sources` **subclasses**
`UniMolTaskContrastiveContinual` and inherits its view builder, its
splits-resolution and its 3D-view handling. It registers **no** new model, no
new architecture and no new loss, so a General checkpoint builds a
bit-identical network. `unimol_contrastive_continual` and
`unimol_contrastive_pilot` are untouched; the new task is an addition, which
`tools/verify_checkpoint_compatibility.py` asserts.

### Validation splits

Held-out sets are **fixed, fully enumerated manifests**, never
source-scheduled. Each split's `manifest_digest` is recorded, so a mismatch
on a shared split invalidates the comparison. The *set* of splits each arm
runs is not the same — see the note below the table.

| split | source | purpose |
|---|---|---|
| `valid` | virtual Ugi held-out | best-checkpoint metric; same manifest in both arms |
| `valid_general` | general ligand `valid.lmdb` | general retention; same manifest in both arms |
| `valid_lnpdb` | LNPDB held-out | **arm B only** during training |

**Arm A runs two subsets, arm B runs three.** That is a real asymmetry, not a
presentational one: arm A has no LNPDB dataset configured, by design, so it
cannot produce a `valid_lnpdb` number during training. Consequences to keep
straight:

* the best-checkpoint metric (`valid`) uses the same manifest in both arms, so
  checkpoint selection is comparable;
* `valid` and `valid_general` are directly comparable between arms;
* `valid_lnpdb` from arm B's training log has **no arm A counterpart** and must
  never be presented as a two-arm comparison.

## 6a. The post-training comparison on identical manifests

The arms are compared after training, not from their training logs. Both
finished checkpoints are evaluated on **one identical set** of fixed
manifests — General, virtual Ugi held-out, and held-out LNPDB — including
held-out LNPDB **for arm A**.

Evaluating arm A on held-out LNPDB does not put LNPDB into arm A's training
sampler: evaluation loads a fixed manifest through the frozen held-out path
and never reaches `SourceWeightedLMDBDataset`, which is the only object that
feeds training presentations. The two are separate code paths, and
`tools/check_experimental_holdout.py --verify-arm-a-eval` asserts exactly that
— that an arm A evaluation configuration carries a LNPDB *evaluation* manifest
and a training LNPDB presentation fraction of 0.0.

Arm A seeing held-out LNPDB for the first time at evaluation is the point: it
is the zero-shot baseline that the 5% arm has to beat.

### The ordering assumption, checked rather than assumed

The exact per-group composition reaches the model only if mini-batch *k* is
index range `[k·G, (k+1)·G)`. That holds when `--batch-size == G`, shuffling
is disabled, and no `EpochShuffleDataset` wraps the training index space —
which is how the task builds it (and why it deliberately does **not** apply
the epoch shuffle that the other tasks do).

`check_source_sampler.py` without `--plan-only` verifies the realised
composition of the first K groups against the schedule and confirms no record
repeats inside a group. Run it before submitting.

### Virtual epochs

The full run is 89.6M presentations. Materialising that index space in
Uni-Core would cost ~717 MB of `int64` plus the batch list. The index space is
therefore one **virtual epoch** (default 5,000 groups ≈ 18 MB) and `set_epoch`
shifts the **global** group index so the schedule *continues* instead of
replaying. The task **verifies at load time** that `set_epoch` actually
reaches the sampler, and refuses to start with a remedy if it does not —
rather than silently repeating epoch 1's molecules for the whole run.

---

## 4. Matched configuration

Both arms print a fingerprint before anything is submitted, and record it to
`<run dir>/matched_configuration.txt` on submission. `--compare` diffs the two.

Pinned identically: task, loss, arch, General checkpoint **and its sha256**,
general replay fraction (0.0), max_steps 200,000, batch size 448, update_freq
1, n_gpu 1, lr 2e-5, warmup 1,000, weight decay 1e-4, seed 1, contrastive
weight 10.0, masked token/coord/dist 0.5/1/5, `contrastive_view_mode`
independent, save and validate interval 1,000, Ugi splits **and its sha256**.

`test_the_two_fingerprints_differ_only_where_expected` asserts the only
differing lines are: `arm`, `model_display_name`, `run_name`,
`lnpdb_fraction`, `lnpdb_splits`, `lnpdb_splits_sha256`,
`virtual_ugi_fraction`, `save_dir`, `valid_subsets`.

### If batch 448 proves infeasible

Report the memory evidence and agree one matched setting for **both** arms.
The arm scripts warn that a different batch size changes the negative pool
(`2B−2` per anchor) and that both arms must use the same value. Gradient
accumulation does **not** recreate 448 contrastive negatives — the pool is one
micro-batch per GPU — and `--update-freq > 1` triggers an explicit warning
saying so. Neither arm's effective group size is ever changed silently.

---

## 5. Output isolation

| | Path |
|---|---|
| training outputs | `/project/yli4/ypan/runs/h200/CMRI_model/arms/<run name>/` |
| Slurm logs | `/project/yli4/ypan/runs/h200/CMRI_model/slurm/` |
| evaluation outputs | `/project/yli4/ypan/heart_evaluation/CMRI_model/` |

The engine launcher refuses any output root other than
`/project/yli4/ypan/runs/h200` or `/project/yli4/ypan/runs/h200/CMRI_model`,
still refuses to write inside `runs/h200/full/`, and the arm library
additionally refuses `runs/h200/continual/` and `heart_pilot_runs`. Run names
are fixed per arm; an existing non-resumable directory produces a warning
before anything is submitted.

---

## 6. Submission safety

Check-only by default. `--submit` **and** `CMRI_CONFIRM_SUBMIT=1` are both
required; neither script calls `sbatch` on its own, and nothing in this
delivery submits a job. The check run prints the plan, the fingerprint, four
read-only pre-flights and the exact paste-ready command.

Arm B additionally **stops at the LNPDB readiness gate** if the receipts are
not in place — verified locally: it exits non-zero with

> LNPDB readiness check failed: report the blocker and request scientific
> review; do NOT lower the 5% fraction

---

## 7. Evaluating the three models afterwards

`CMRI_model-General`, arm A and arm B on **identical** held-out general,
virtual, LNPDB and (when labels exist) experimental datasets, with
`evaluate_contrastive_batch448.py` at group 448 and the matched manifests.
Report domain improvement **and** retention together: an arm that gains on
LNPDB while losing on general or virtual has traded, not improved.

No efficacy claim may be made before those numbers exist. Nothing in this
delivery claims one.

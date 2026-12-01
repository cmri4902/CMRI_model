# Task 1 — audit of the H200 General pretraining, before changing anything

**Verdict: no scientific implementation defect found in the contrastive
objective. The ~0.0009 figure is a logging/measurement-scale artefact of the
batch-8 evaluation, not a training defect, and it must never have been
compared with the 0.624 total loss. No General retraining is warranted.**

Everything below is traced to a file in the input archives. Where something
could not be verified without HPC access it is labelled **UNAVAILABLE**, not
estimated.

---

## 1. What the criterion actually computes

Source: `model/unimol/losses/unimol_contrastive.py`, class `NT_Xent`, used by
registered loss `unimol_contrastive`.

```python
sim = cosine(z, z) / 0.1                 # z = cat(z_i, z_j), shape (2B, D)
sim_i_j = diag(sim,  B);  sim_j_i = diag(sim, -B)
positive_samples = cat(sim_i_j, sim_j_i).reshape(N, 1)      # N = 2B
negative_samples = sim[mask].reshape(N, -1)                 # self + partner excluded
loss = CrossEntropyLoss(reduction="sum")(cat(pos, neg), zeros(N)) / N
```

Confirmed by reading the code:

* temperature **0.1**, cosine similarity, summed cross-entropy divided by
  `2 * B * world_size`;
* `mask_correlated_samples` zeroes the diagonal and both `(i, B+i)` and
  `(B+i, i)`, so **self and the paired positive are excluded** from the
  negatives — each anchor has exactly `2B - 2`;
* `GatherLayer` gathers across ranks when `torch.distributed` is initialised.
  The H200 runs used `n_gpu = 1`, so `world_size = 1` and `N = 2B`.

**On one GPU: B = 448 → 894 negatives per anchor; B = 8 → 14.** This matches
the brief exactly and is the single most important number in this audit.

### What `encoder_rep` is

`UniMolLossContrastive.forward` does `zis, zjs = encoder_rep.chunk(2)`. The
sixth value the model returns is **not** the raw encoder output. From
`model/unimol/models/unimol_contrastive.py`:

```python
molecule_embedding = encoder_rep[:, 0, :]        # CLS token
molecule_embedding = self.proj_head(molecule_embedding)   # Linear-ReLU-Linear
molecule_embedding = F.normalize(molecule_embedding, dim=-1)
```

So the objective operates on the **L2-normalised projector output**, which is
why the stored `projected_view*.npy` arrays are sufficient to recompute the
loss exactly, and why `z0 @ z1.T` is already a cosine.

### Where the two views come from

`model/unimol/tasks/unimol_contrastive.py`:
`PairSampledNestedDictionaryDataset.collater` builds
`[view_0 of every sample] + [view_1 of every sample]`, so a `--batch-size B`
mini-batch is **2B rows**, and `chunk(2)` splits it back into two aligned
blocks of B. With `--contrastive-view-mode independent` (the H200 setting,
confirmed in the checkpoint args) the second view is built from a second data
pipeline seeded with `seed + view_seed_offset`, so conformer, mask and
coordinate noise are sampled independently. Positive index mapping is
positional and correct: row `k` of view 0 pairs with row `k` of view 1, which
is exactly `diag(sim, B)`.

**No defect found** in: projector, independent view augmentation, loss
weighting, temperature, positive index mapping, self/duplicate exclusion,
effective contrastive pool vs optimizer batch size, or distributed behaviour.

---

## 2. The logging question, settled

`forward` returns `(loss, 1, logging_output)` and sets
`logging_output["sample_size"] = 1`. `reduce_metrics` then divides every
component by `sum(sample_size)`.

So `sample_size` is **the number of forward calls (mini-batches)**, not a
token count and not a molecule count. Therefore:

* `contrastive_loss` as logged = **mean over mini-batches of the unweighted
  NT-Xent**;
* `loss` as logged = mean over mini-batches of the **weighted total**;
* both are per-batch means, so they are mutually consistent and the reported
  **0.624 is a weighted total**.

The brief warned not to infer a defect from a logging-scale discrepancy. That
warning is correct, and the audit confirms there is no discrepancy to explain:
the reducer is self-consistent. The gradient uses `loss` as returned, so the
`sample_size = 1` convention does not scale the gradient either.

**One caveat that does follow from this:** with `update_freq > 1`, Uni-Core
accumulates several forward calls per optimizer update. The logged mean would
then be over micro-batches, and the contrastive negative pool stays at one
micro-batch regardless. The H200 General run used `update_freq = 1`, so this
did not apply — but it is why both new arms pin `update_freq = 1` and why the
arm scripts warn loudly if it is raised.

---

## 3. Why 0.0009 and 0.624 are not comparable — demonstrated, not asserted

Three distinct reasons, two of them quantified on real data.

### 3.1 Weighted total vs unweighted component

0.624 is `loss`: `0.5·masked_token + 1·masked_coord + 5·masked_dist +
0.01·x_norm + 0.01·delta_pair + 10·contrastive` — using the **General** stage
weights recorded in the checkpoint (`masked_token 1.0, masked_coord 5.0,
masked_dist 10.0, contrastive 10.0`). 0.0009 is the **unweighted** contrastive
component alone. Even at the same group size these are different quantities.

### 3.2 NT-Xent scales with the number of negatives

Measured locally on the **real** H200 projector embeddings from
`h200_best_embeddings/full_n192_seed17` (192 held-out ligand molecules,
view-0/view-1 norms 1.000000, all finite) with
`validation/scripts/smoke_ntxent_h200_archive.py`:

| contrastive group | negatives per anchor | NT-Xent | loss / negative |
|---|---|---|---|
| 8 | 14 | 0.000772 | 5.514e-05 |
| 16 | 30 | 0.001657 | 5.524e-05 |
| 48 | 94 | 0.005136 | 5.464e-05 |
| 96 | 190 | 0.010310 | 5.426e-05 |
| 192 | 382 | 0.020849 | 5.458e-05 |

`loss / negatives` is constant to **1.78%** across a 27-fold range. NT-Xent
here is **linear in the negative count** and nothing else. That is expected
when positives are well separated (positive cosine ≈ 0.996, cross-view
off-diagonal ≈ 0.0005, 1/T = 10): the row loss is
`log(1 + K·E[exp((neg-pos)/T)]) ≈ K·c`.

Two consequences:

1. The group-8 value measured here, **0.000772**, independently reproduces the
   brief's reported batch-8 contrastive loss of **~0.0009** on different
   molecules. The reported figure is confirmed as an unweighted batch-8
   NT-Xent.
2. Extrapolating the same constant to 894 negatives gives **≈ 0.049** — about
   **64× the batch-8 number**.

> **≈ 0.049 IS NOT A MEASURED RESULT.** It is an order-of-magnitude
> expectation obtained by extrapolating a linear fit from **192** molecules to
> a group size those 192 molecules cannot form. It must never be quoted as the
> 10K batch-448 evaluation, never appear in a figure, a table or a manuscript
> as a measurement, and never be compared with the 0.624 weighted total. The
> real batch-448 value comes only from `evaluate_contrastive_batch448.py` run
> against the real 10K arrays on the HPC (Task 3), and until that has run the
> correct statement is *"not yet measured"*.

The script that produces it names it
`extrapolated_group_448_ntxent_EXPECTATION_ONLY` and carries an
`extrapolation_caveat` field, so the label travels with the number into any
JSON that consumes it. A test asserts that naming.

### 3.3 Different data

The 0.624 is the training-time validation loss over the full 98,844-record
validation split; the 10K evaluations use a 10,000-record manifest. Even at
matched group size these are different populations.

**Conclusion.** The ~0.0009 is exactly what a correctly-implemented NT-Xent
produces at B = 8 for a well-trained encoder. It is not evidence of a training
defect. **No General retraining is warranted, and none is performed.**

---

## 4. Historical per-component curves

**UNAVAILABLE.** Reconstructing the per-component training and validation
curves needs the Slurm logs under `/project/yli4/ypan/runs/h200/slurm/` or a
TensorBoard event file; neither is in the archives, and this revision had no
HPC access.

What IS available, from the checkpoint and its evaluation summary:

| Quantity | Value | Source |
|---|---|---|
| best total validation loss | 0.624 | `checkpoint_last` metadata |
| `best_matches_checkpoint_best_val_loss` | true | same |
| updates at save | 1,000,000 | same |
| train iterator position | epoch 24, iteration 35,847 | same |
| cumulative training time | 335,503 s (93.2 h) | same |

**No curve has been manufactured.** `figure1_revision.py` accepts an optional
`--history` JSON with a historical batch-448 training contrastive value and
plots it as its own, separately labelled series; without that file the series
simply does not appear. A frozen evaluation is never relabelled as a training
trajectory — that is why every Task 3 output is stamped **FROZEN REGROUPED
EVALUATION**.

To recover the curves on the HPC:

```bash
ls -la /project/yli4/ypan/runs/h200/slurm/
grep -h 'valid' /project/yli4/ypan/runs/h200/slurm/heart-h200-full-*.out \
  | grep -o '{.*}' > /project/yli4/ypan/heart_evaluation/CMRI_model/general/history_raw.jsonl
# then extract contrastive_loss / masked_token_loss / loss per num_updates,
# recording units (unweighted component vs weighted total) and the sample count
```

If no component logs exist, record that and stop. Do not substitute a frozen
evaluation.

---

## 5. Unit tests

`validation/tests/test_cmri_ntxent.py` — **31 passed, 1 skipped**
(the skip is the torch cross-check; torch is not installed on the laptop).

Synthetic tests that pin the objective:

* agreement with an **independent naive implementation** that builds the full
  2N×2N matrix and the explicit mask, sharing no code path — matched to
  `rel=1e-11` at B = 2, 3, 8, 32, 64;
* a **closed form** for orthogonal negatives and perfect positives,
  `log(exp(1/T) + (2B-2)) - 1/T`, reproduced to `abs=1e-12`, which pins the
  temperature, the `1/(2B)` normalisation and the `2B-2` negative count
  simultaneously;
* 894 negatives at B = 448 and 14 at B = 8;
* monotonic growth of NT-Xent with group size;
* chunked and unchunked evaluation agree to 1e-12;
* numerical stability at 1/T = 10 with identical embeddings (a naive `exp()`
  overflows; the log-sum-exp path returns `log(2B-1)` exactly).

A torch-based test of the original criterion is included and **runs
automatically wherever torch is installed** (`heart_gpu` on CMRI). It
transcribes `NT_Xent`'s maths and asserts agreement to `rel=1e-10`. **Run it
on the HPC to complete this audit** — the laptop skip is recorded as a skip,
not as a pass.

---

## 6. Checkpoint smoke test

**Not executed here.** The checkpoint is not in the archives (correctly — it
must never be copied into the repository). `tools/verify_checkpoint_compatibility.py`
ran in `--static` mode: **5 passed, 1 skipped**, the skip being the strict
state-dict load, which needs the real checkpoint on the HPC.

The 192-molecule archive supported a real **numerical** smoke test (§3.2), as
the brief anticipated. It cannot support a 448 or a 10K result and is not used
for one anywhere.

---

## 7. Residual risks, stated plainly

| Risk | Assessment |
|---|---|
| Duplicate molecules inside a contrastive group are **false negatives** | Real, and intrinsic to NT-Xent. The Ugi Priority-1 audit found 0 exact duplicates in 15,182,715 indexed records, so at B = 448 the expected count is very low. Quantifiable per group by the opt-in `identity_aware_ntxent_loss_DIAGNOSTIC`. The reproduction never changes the negative policy. |
| `contrastive_view_mode=independent` differs from LUMI | Deliberate, documented in the task docstring as HEART patch P3, and recorded in the checkpoint args. Not a defect; a divergence from the reference that both arms inherit identically. |
| fp16 forward, float32 reduction | Expected to give small deviations from a float64 recomputation. `evaluate_contrastive_batch448.py` reports the observed tolerance per batch rather than asserting one. |
| `update_freq > 1` would log per micro-batch | Did not apply (General used 1). Both arms pin 1 and warn if raised. |

**No condition was found that should stop a production launch.**

---

## 8. What a reviewer should check next, on the HPC

1. Run `pytest validation/tests/test_cmri_ntxent.py` inside `heart_gpu` so the
   torch cross-check actually executes.
2. Run `tools/verify_checkpoint_compatibility.py` without `--static`.
3. Run `evaluate_contrastive_batch448.py` on both 10K splits and confirm the
   batch-8 reproduction passes before trusting the batch-448 numbers.
4. Recover the historical component curves from the Slurm logs, or record
   that they do not exist.

Exact commands: `docs/08_HPC_EXECUTION.md`.

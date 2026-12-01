# Protocol for a future comparison with LUMI-lab

**No performance comparison with LUMI-lab is claimed anywhere in this
delivery, and none is supported by the evidence that currently exists.** This
document records what such a comparison would require, so that it can be done
properly later rather than improvised.

---

## 1. Three different things that must not be conflated

| | What it is |
|---|---|
| **The published LUMI-lab model** | weights trained by the LUMI-lab authors on their data with their recipe |
| **The published LUMI-lab dataset** | the molecular library they released |
| **Our virtual Ugi library** | **our** enumeration, built by this project from LUMI-lab-derived *building blocks* (`LUMI_virtual_library_training_lipidLike.xlsx`), with our own QC, conformers, dedup, splits and LMDB writer |

`CMRI_model-Ugi` is continually pretrained on the **third** of these. It is
not LUMI-lab's model and it was not trained on LUMI-lab's released dataset.
Calling our library "the LUMI-lab library" would be wrong.

**Provenance to verify before any comparison:** which LUMI-lab release the
building-block workbook came from, its licence and citation, whether the
published library is the enumeration of exactly those blocks, and whether the
reaction/filters we applied match theirs. The code lineage is already
recorded: the task, model and loss carry LUMI-lab source headers (commit
`611e02b`) and `model/unimol/LICENSE.LUMI-lab` and `THIRD_PARTY_NOTICES.md`
are preserved. The scientific reference values (lr 2e-5, warmup 1,000, 200,000
updates, loss weights, data weights) come from LUMI's `continual_pretrain.sh`.

## 2. Our documented divergences

These exist already and must be stated in any comparison, because they make a
naive head-to-head unfair in **both** directions:

| Divergence | Where |
|---|---|
| `--contrastive-view-mode independent` — LUMI's mixed-sampling task calls `ds[index]` twice through LRU-cached, `(seed, epoch, index)`-seeded modules, so its two "views" are byte-identical and the positives differ only by dropout. Ours samples conformer, mask and coordinate noise independently | HEART patch P3, task docstring |
| `--invalid-smiles-policy` for the training-time 2D conformer | patch P6 |
| shared LMDB reader / single 2D-conformer step across views | task docstring |
| integer-keyed LMDBs and index-based sampling instead of materialised SMILES keys | `merged_sampling_dataset.py` H1 |
| explicit per-dataset RNG instead of the global NumPy RNG | H2 |
| General replay **derived from the reference data weights** (General 0.5, Virtual 1.0) rather than set by hand, and an exact per-group composition instead of LUMI's per-epoch subset sampling — the proportions agree, the mechanism differs | `docs/04_CONTINUAL_ARMS_DESIGN.md` §2 |
| 5% expressed per contrastive group, not as a per-epoch data weight | §1 of the same |

## 3. What a fair comparison needs

1. **Matched molecular identities.** Compare on a set both models can be
   evaluated on, with identities canonicalised the same way (RDKit canonical
   isomeric SMILES), and report the intersection size — not two numbers from
   two different sets.
2. **Matched labels and assay conditions.** Same assay, cell type,
   formulation, RNA cargo, units and log transform. Unmatched conditions are
   reported as unmatched, never pooled.
3. **Matched held-out splits.** Their test molecules must be excluded from
   *our* pretraining and ours from theirs, as far as each is knowable.
   Unknowable overlap is stated as a limitation, not assumed to be zero.
4. **Matched metrics at a matched measurement scale.** NT-Xent is only
   comparable at the same contrastive group size and temperature. Downstream
   metrics must use the same error measure on the same transform.
5. **Matched evaluation code.** Run both through the same evaluator. Numbers
   quoted from a paper were produced by a different pipeline.
6. **Declared compute and budget.** Updates, batch size, negatives per anchor,
   parameters, and whether the comparison is at matched compute or matched
   data.

Where any of these cannot be matched, say so explicitly and **do not claim a
fair head-to-head**. A partial comparison is publishable if its limitations
are stated; an unqualified one is not.

## 4. Ordering

The internal comparison comes first and is self-contained:

**`CMRI_model-General` vs `CMRI_model-Ugi` vs `CMRI_model-Ugi-LNPDB`** — same
checkpoint start, same budget, same objective, same evaluation manifests, one
intended difference. That comparison needs no external baseline to be valid,
and is what this delivery prepares.

A LUMI-lab comparison is a **separate, later** piece of work requiring its own
authorisation, data access and protocol review. Until it is done:

* do not describe `CMRI_model-Ugi` as matching or beating LUMI-lab;
* do not describe our virtual library as the LUMI-lab library;
* do not quote a LUMI-lab number next to one of ours as though the two were
  measured the same way.

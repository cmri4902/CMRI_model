# Task 7 — LNPDB readiness and the data-imbalance design

**Status: NOT VERIFIED HERE. Arm B must not be submitted until the readiness
gates pass on the HPC.**

---

## 1. Why the state is genuinely unknown

The Nov 18 audit
(`validation/evidence/lnpdb/ugi_lnpdb_priority2_evidence/summary.json`) records:

```
decision.status            : ANALYSIS_COMPLETE_INTEGRATION_NOT_STARTED
full_3d_generation         : NOT_RUN
production_loader_3source  : NOT_TESTED
general_overlap            : NOT_CHECKED
```

Subsequent HPC command notes show that generation and finalisation were
**attempted** after that audit. So the current state is neither "missing" nor
"complete", and this revision had no HPC access to settle it.

`pretrain/tools/check_lnpdb_readiness.py` reads the **current** receipts and
reports which gates are met. It is read-only: it never regenerates data, never
relaxes a QC limit and never writes into the LNPDB tree.

Verified locally against an unready fixture: it correctly reports **7 gates
failed** and exits 1.

## 2. The gates

| Gate | Requirement |
|---|---|
| **G1** | `splits.json` exists, `complete: true`, not `smoke`, train/valid non-empty and disjoint |
| **G2** | every named LMDB exists, uses contiguous ASCII integer keys `0..N-1`, and its record count matches the finalised manifest |
| **G3** | `manifest.json` and `quality_report.json` present; the sha256 recorded in `splits.json` matches the manifest on disk |
| **G4** | a stage-05/06 receipt `library_ready.json` exists and the quality report lists no exceeded limit. **A production library with a failed QC stage gets no receipt**; the warning alone is not enough |
| **G5** | if a 3D-prefix view is configured it validates against this LMDB root, and every per-shard index matches the shard's record count and sha256 with all counts in 1..10. **A stored 2D fill-in slot is never accepted as a 3D conformer** |
| **G6** | a **verified** train-exclusion manifest exists — not the Nov 18 *proposal* |
| **G7** | the real post-QC training identity count is reported, so the sampler arithmetic uses it |

G5 defaults to **fail** when no view is supplied: without a validated
3D-prefix index the loader may sample a stored 2D fill-in slot as a 3D
conformer. Supply the stage-06 view, or show the receipt proving the build
stores only verified 3D slots.

### Deliberately unverified, and reported as such

| Item | Why it matters |
|---|---|
| **C1** exact-match identity evidence only | the Nov 18 audit used BLAKE2b-128 over RDKit canonical isomeric SMILES and found **0 exact matches** to the indexed virtual Ugi library. **Near-neighbour overlap was not measured** and must not be reported as "no overlap" |
| **C2** reserved 1,056-molecule experimental set | not checked. If that identity list cannot be found, **no clean-holdout claim** may be made for any experimental evaluation |
| **C3** general-pretraining overlap | `NOT_CHECKED` in the audit; a transductive-vs-unseen split of any LNPDB result is unsupported until measured |

The tool does not re-canonicalise SMILES, so it cannot by itself prove the
absence of contamination. It reports what evidence exists and flags the rest.

## 3. Counts, reconciled

| Quantity | Value | Cross-check |
|---|---|---|
| raw LNPDB rows | 19,797 | — |
| unique canonical neutral ILs | 12,835 | assessment CSV has exactly 12,835 rows |
| Ugi-like / non-Ugi-like | 976 / 11,859 | column sums match |
| exact matches to the virtual Ugi library | 0 | `matched_ugi` sums to 0 |
| proposed train source | 11,571 | CSV has 11,571 rows |
| proposed evaluation holdout | **1,259** | CSV has 1,259 rows |
| structural QC review | 5 | 11,571 + 1,259 + 5 = 12,835 ✓ |

**The 1,259 vs 1,261 discrepancy.** The routed count of **1,259** reconciles:
the three routes sum exactly to 12,835 and the holdout CSV has 1,259 rows. The
1,261 is the publication-based proposal *before* two identities were diverted
to `STRUCTURE_QC_REVIEW`. Neither is authoritative for training — both are
proposals. Gate **G7** reports the real post-QC count from the actual split
manifests.

**The 3D pilot was 10 of 40 compatible** (29 no valid 3D, 1 heavy-atom limit)
on a small stratified sample. That is not a full-dataset success rate and is
**not extrapolated anywhere** in this revision. If the real post-QC count is
far below 11,571, the exposure arithmetic changes sharply and must be
recomputed before arm B is approved.

## 4. The sampling design

Full rationale in `docs/04_CONTINUAL_ARMS_DESIGN.md` §1. In brief:

* Raw concatenation gives **0.0763%** LNPDB — less than one molecule per
  448-group, so most groups would contain none.
* The design is **5% of molecule presentations per contrastive group**:
  22 or 23 of every 448, from the deterministic integer schedule
  `count(g) = floor((g+1)·G·f) − floor(g·G·f)`.
* Over 200,000 groups: exactly **4,480,000** LNPDB presentations =
  **5.000000%**, verified by counting.
* At 11,571 identities that is **~387 exposures each** — a real memorisation
  risk, which is why `valid_lnpdb` is monitored.
* **Replacement at a fixed budget.** Arm B does not train longer than arm A.
* Within a group: distinct records, so no molecule is its own negative.
  Between groups: repetition is unavoidable and is reported, not hidden.
* Uniform sampling over unique eligible identities is the **first**
  implementation. Morgan clustering or square-root cluster weighting is an
  option only after diversity and repeated-rare-cluster caps are reported.
  Murcko scaffolds alone miss many acyclic lipids (the audit found 6,752
  acyclic/empty Murcko of 12,835), so Murcko must not be the sole basis.
* `--general-data-weight` / `--lipid-data-weight` are **per-epoch dataset
  fractions**, not per-batch source fractions. They are never reused to mean
  the new design.

## 5. If readiness fails

Report the blocker and request scientific review. Specifically **do not**:

* lower the 5% fraction to fit a smaller pool;
* extend or shorten the matched training budget to compensate;
* relax a stage-05 QC limit;
* substitute another source;
* accept a 2D fallback slot as a 3D conformer;
* treat the proposed holdout as a verified one.

The loader enforces the first of these itself: a pool too small to fill a
group without repetition raises before training starts, with
*"do not silently lower the fraction"* in the message. Arm B's entry point
stops at the readiness gate with the same instruction.

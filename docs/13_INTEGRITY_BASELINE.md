# The General baseline integrity failure — investigated and explained

One test fails in this delivery:

```
model/pretrain/tests/integration/test_v2_general_baseline.py
    test_protected_files_are_byte_identical_to_upstream
```

This document gives the exact files, the expected and actual hashes, the cause
of each difference, the evidence, and a proposed resolution. **Nothing was
regenerated, skipped, weakened or edited to make the test pass.** The test
still fails, deliberately, and it should keep failing until CMRI decides.

Reproduce everything here with:

```bash
python tools/explain_baseline_mismatch.py \
    --json-out reports/integrity/baseline_mismatch.json
```

That tool is read-only: it never writes the manifest and never touches a
protected file. Its recorded output is in
`reports/integrity/baseline_mismatch.json`.

---

## 1. What the gate checks

`config/general_baseline_manifest.json` pins **69 protected files** to the
git blob SHA-1 they had at upstream commit
`73a5f9d4a624a37dfad0f943093187af06bae5e3` of
`github.com/andypan0214/heart-molecular-pretraining`. A file passes if it is
byte-identical to that, **or** byte-identical to a hash-pinned entry in
`approved_path_migrations` — a reviewed exception for the CMRI deployment-path
rewrite. Current state:

| | count |
|---|---|
| protected files | 69 |
| byte-identical to upstream | 55 |
| matching an approved hash-pinned migration | 12 |
| **mismatching** | **2** |

Both mismatches are notebooks. **No training script, task, model, loss, data
module or config is affected** — all 55 of those are byte-identical.

## 2. The two files

### 2.1 `model/HEART_H200_checkpoint_best_embedding_evaluation.ipynb`

| | |
|---|---|
| expected (upstream `73a5f9d`) | `ea11aa2fbb051f7e7c858ddcd4f5b62f48dc2cb3` |
| approved migration hash | `57a54e956b804081d4e0049e1301ae5ad83c7ba5` |
| **actual** | `3602fb78953cf62858af86d4d48cecdbb0518934` |
| size | 94,741 bytes · 31 cells |

This file was **already approved once** for the deployment-path rewrite, then
changed again. Diffing the current bytes against the upstream blob accounts
for the difference completely, in four independent causes:

1. **Cell 3 source — HPC deployment paths only.** One cell of 31 differs, and
   only in absolute paths:
   `/home/ypan/heart_liver/model_train/…` → `/project/yli4/ypan/…` for
   `DATA_DIR`, `T4_RUN_DIR`, `CHECKPOINT`, `CHECKPOINT_LAST`, `H200_RUN_DIR`
   and `OUTPUT_DIR`. This is exactly the reason already recorded in the
   approved entry: *"Home-code / Project-data / Slurm-log path and associated
   human-readable documentation only"*. The other 30 cells are identical.
2. **Two execution outputs.** Cells 2 and 3 carry outputs with execution
   counts 1 and 2 — someone ran the first two cells in the `heart_gpu` kernel
   on the HPC and saved. See §3; this is the most informative part.
3. **`metadata.language_info` expanded.** `{"name": "python", "version":
   "3.11"}` → the full Jupyter-populated block (`codemirror_mode`,
   `file_extension`, `mimetype`, `nbconvert_exporter`, `pygments_lexer`,
   `version: 3.11.18`). Written by Jupyter on save, not by a human.
4. **Per-cell JSON key order** differs in 22 of 31 cells (`id` moves
   position). A serialiser-level artefact of a different nbformat version.

No code changed. Nothing scientific changed.

### 2.2 `model/pretrain/notebooks/HEART_HPC_Validation.ipynb`

| | |
|---|---|
| expected (upstream `73a5f9d`) | `27d94cb3aa766698b93676a52f5bd1d22fbfb705` |
| approved migration hash | *(none — this file has no approved entry)* |
| **actual** | `53502058a7f47b82f784349eac09f445057c0403` |
| size | 42,897 bytes · 50 cells |

**Every one of the 50 cell sources is byte-identical to upstream.** There are
no outputs in either version. The entire byte difference is:

1. **`metadata.kernelspec.display_name`**: `"Python 3.11 (heart_gpu)"` →
   `"Python (heart_gpu)"`.
2. **`metadata.language_info` expanded**, exactly as above.
3. **Per-cell JSON key order** differs in all 50 cells.

All three are written by Jupyter when the notebook is opened and saved against
the `heart_gpu` kernel. This file was **opened, not edited**.

## 3. The strongest piece of evidence

Cell 3 of the first notebook recorded a real exception, and it is the notebook's
*own safety interlock* firing:

```
RuntimeError: H200 evaluation locked: first verify Job 1013079 has finished
and checkpoint_best.pt is no longer being written. Only then set
H200_EVALUATION_APPROVED=True in A2 and restart/run from A1.
```

So the sequence was: someone opened the notebook on CMRI, ran cell A1
(environment verification — it passed), ran cell A2, which **refused to
proceed** because H200 job `1013079` was still writing
`checkpoint_best.pt`, and saved the notebook. That is the guard working as
designed, and it is why the bytes changed.

Cell A1's output is independently useful — it is a contemporaneous record of
the real environment, and it corroborates every pinned version:

```
sys.executable : /home/ypan/.conda/envs/heart_gpu/bin/python
sys.prefix     : /home/ypan/.conda/envs/heart_gpu
python         : 3.11.18
torch          : 2.2.2+cu121 | CUDA build: 12.1 | cuda available: True
numpy          : 1.26.4
  scipy 1.13.1 · lmdb 1.8.1 · rdkit 2024.09.6 · matplotlib 3.11.2
  sklearn 1.5.2 · pandas 2.2.3 · umap NOT AVAILABLE
```

**This answers an open question from the handoff:** the exact HPC interpreter
is **Python 3.11.18**. It was previously listed as "to be verified on HPC".
`umap-learn` is absent and the notebook skips UMAP rather than installing it.

## 4. Provenance — this was not introduced here

The mismatching bytes are identical in three independent copies:

| copy | nb 1 | nb 2 |
|---|---|---|
| `heart-molecular-pretraining (1).zip` (Nov 25 snapshot, pristine) | `3602fb78…` | `53502058…` |
| Jupyter autosave `.ipynb_checkpoints/…-checkpoint.ipynb` in that ZIP | `3602fb78…` | `53502058…` |
| this delivery | `3602fb78…` | `53502058…` |

All three agree, and all three disagree with the manifest. The mismatch
**predates this revision work and was not caused by it**. No file in this
delivery modified either notebook.

## 5. Why it was not "fixed"

Four tempting shortcuts, and why each was refused:

* **Regenerate the manifest.** It would erase the only record that these files
  ever diverged, including the execution evidence in §3, and would silently
  re-bless whatever else might have changed. The manifest is the evidence.
* **Weaken the contract** (hash notebooks after stripping outputs, or exclude
  notebooks). That would permanently stop detecting real edits to two files
  that are protected precisely because they produced published numbers.
* **Skip or xfail the test.** The failure is the signal. A green suite that
  hides it is worse than a red one that reports it.
* **Edit the protected notebooks** to match the recorded hash. That would
  destroy a genuine HPC execution record and reintroduce the pre-migration
  paths, which are wrong for CMRI.

## 6. Proposed resolution

The manifest already has the correct mechanism, and it is exact: one
hash-pinned entry per file in `approved_path_migrations`. Twelve files already
use it.

**Recommended:** CMRI reviews §2 and §3 and, if satisfied, adds two entries —
updating the existing one for notebook 1 and adding a new one for notebook 2:

```json
"model/HEART_H200_checkpoint_best_embedding_evaluation.ipynb": {
  "new_git_blob_sha1": "3602fb78953cf62858af86d4d48cecdbb0518934",
  "reason": "Home-code / Project-data / Slurm-log path migration (as previously approved), plus Jupyter-written language_info metadata, nbformat key ordering, and the A1/A2 execution record in which the notebook's own H200_EVALUATION_APPROVED interlock refused to run while job 1013079 was still writing checkpoint_best.pt. No code change: 30 of 31 cell sources byte-identical to upstream 73a5f9d, the 31st differs only in absolute paths."
},
"model/pretrain/notebooks/HEART_HPC_Validation.ipynb": {
  "new_git_blob_sha1": "53502058a7f47b82f784349eac09f445057c0403",
  "reason": "Jupyter-written metadata only (kernelspec.display_name, expanded language_info) and nbformat per-cell key ordering. All 50 cell sources byte-identical to upstream 73a5f9d; no outputs in either version."
}
```

This keeps the gate exact: both files remain pinned to a specific hash, and
**any further change still fails the test**. It is a reviewed approval of a
known state, not a relaxation.

Two things to note before approving:

* `MUST_BE_PROTECTED` in the test lists notebook 1 but not notebook 2;
  `test_general_files_are_in_the_protected_manifest` asserts
  `not baseline.is_modifiable(p)` for the listed files. Adding an
  `approved_path_migrations` entry does not make a file modifiable, so that
  test is unaffected — verify after the change.
* It would be reasonable instead to **strip the two execution outputs from
  notebook 1** and approve that cleaner state, provided the A1 environment
  record in §3 is preserved somewhere first — it is quoted in full above and
  in `reports/integrity/baseline_mismatch.json`, so it would not be lost.

**This is a CMRI decision and has not been made here.** Until it is, the test
fails and the delivery reports it as a known, explained, pre-existing failure.

## 7. Verifying independently on the HPC

The upstream blobs were fetched from `andypan0214/heart-molecular-pretraining`
with authorised `gh` access. On the HPC, point the tool at a local clone and
no network is used:

```bash
python tools/explain_baseline_mismatch.py \
    --upstream-dir /path/to/heart-molecular-pretraining-clone \
    --json-out reports/integrity/baseline_mismatch_hpc.json
```

Exit 0 means every mismatch is explained and benign; exit 1 means a real code
change or an unexplained byte difference was found and must not be approved.

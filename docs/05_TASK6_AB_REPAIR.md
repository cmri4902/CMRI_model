# Task 6 — repairing the historical A/B comparison notebook

**The failure.** `CMRI_Model_AB_comparison.ipynb` cell 16 (execution count 10)
ended in:

```
KeyError: 'unimol_contrastive_pilot'
```

raised inside `chemistry_tests.generate_external_embeddings`.

---

## 1. Root cause — found, not guessed

`chemistry_tests.py` does:

```python
import unimol
from unicore import tasks
cp  = torch.load(checkpoint, ...)
cfg = cp['args']                       # task == 'unimol_contrastive_pilot'
task = tasks.setup_task(cfg)           # -> TASK_REGISTRY[cfg.task]   KeyError
```

`unimol/tasks/__init__.py` auto-imports **every** `*.py` beside it, so the
pilot task registers itself — **provided the file is there**. It is there in
the Nov 25 active snapshot. It was not there in the checkout the notebook
actually loaded.

Cell 2 of the notebook:

```python
REPO = next((x for x in [HOME/'heart-molecular-pretraining-v2',
                         Path('/scratch/.../heart-molecular-pretraining-v2')]
             if (x/'model/unimol/tasks/unimol_contrastive.py').is_file()),
            HOME/'heart-molecular-pretraining-v2')
```

Three compounding problems:

1. **It prefers the rollback checkout.** `PROJECT_PATH_AUDIT.md` (Nov 16)
   records the no-suffix directory as *active* and `-v2` as *rollback*. The
   `-v2` tree predates `unimol/tasks/unimol_contrastive_pilot.py`.
2. **Its test cannot distinguish the two.** It asks whether
   `unimol_contrastive.py` exists — true in **both** checkouts. The condition
   could never have selected correctly.
3. **It falls back to `-v2` even when nothing matches**, so a misconfiguration
   silently becomes the wrong checkout rather than an error.

The notebook's own executed output confirms it:

```
unimol: /mnt/home/ypan/heart_liver/model_train/heart-molecular-pretraining-v2/model/unimol/__init__.py
```

The General cells passed, because `unimol_contrastive` exists in both trees.
Only the **pilot** checkpoints needed the missing task, which is why the
failure appeared late, in section 6, after a long GPU inference had already
run.

**It is not a Uni-Core version problem, not an import-order problem and not a
checkpoint-args problem.** It is a source-selection problem.

---

## 2. The fix

`validation/scripts/cmri_source_config.py` (16 unit tests, all passing):

1. **`resolve_source()`** takes ONE explicit checkout. No candidate list, no
   fallback. It validates the tree, reports which task modules it contains,
   and **refuses a `-v2` rollback checkout** unless `allow_rollback=True` is
   passed deliberately — with the audit's reasoning in the error message.
2. **`check_task_registry()`** imports the user module exactly as
   `unicore-train --user-dir ./unimol` does and verifies every required task
   is registered **in the first cell**, listing what *is* registered and what
   to do. A two-hour failure becomes a five-second one.
3. **`required_tasks_for()`** reads the task name out of **each checkpoint's
   own args**, so the preflight checks what this comparison actually needs
   rather than a hardcoded list.
4. **`install_import_path()`** detects a `unimol` already imported from a
   different checkout — Python caches imports, so without this check a kernel
   that touched the wrong tree first would silently keep running its code —
   and tells the user to restart the kernel.

A missing task is **never substituted**. A checkpoint must be rebuilt with the
task it was trained with.

---

## 3. What was preserved

* **The original notebook is untouched**, with every executed output including
  the traceback, at `validation/notebooks/lnpdb/CMRI_Model_AB_comparison.ipynb`.
  It is the historical record.
* The repaired notebook is a **new file**:
  `CMRI_Model_AB_comparison_repaired.ipynb`.
* Pilot run names, job names, task name and the evidence directory are
  unchanged. No pilot artifact is modified and **no pilot training is re-run**.

---

## 4. Evaluation in the repaired notebook

* Task 3's `evaluate_contrastive_batch448.py` at **group 448** across General,
  A and B on **identical fixed manifests**.
* Real group counts, reported explicitly. At `N_EVAL = 1000`: **2 full groups
  of 448 (896 records) + a 104-record remainder**, reported separately and
  never averaged into the group-448 mean.
* Checkpoint metadata, sha256 and the actual update counter are read.
  `checkpoint_last.pt` is never assumed to be at step 5,000.
* If the frozen evaluation triplets are absent, the notebook writes a
  **BLOCKED** status file and produces no number.

---

## 5. What the pilots can and cannot support

The historical pilots were **General replay + Ugi** versus **General replay +
Ugi with 5% LNPDB within the lipid stream, sampled with replacement**, over
5,000 updates, one seed.

* They are **not** the new production arms (no replay, 5% of presentations per
  group, no in-group repeats) and must never be relabelled as them.
* A lower mixed **training** loss is not evidence; NT-Xent depends on group
  size and temperature.
* LNPDB held-out numbers are not clean held-out evidence until a **verified**
  train-exclusion manifest exists. The Nov 18 holdout is a *proposal*
  (`holdout_is_proposal_only: true`), and its 1,261 publication-based count
  disagrees with the 1,259 routed count (reconciled in
  `docs/01_RECONCILIATION_REPORT.md` §9).
* Overlap with general pretraining is `NOT_CHECKED`; overlap with the reserved
  1,056-molecule set is unverified. No transductive-vs-unseen claim is
  supported.
* A mechanism claim needs a matched non-LNPDB auxiliary control at equal
  exposure and more than one training seed. Neither exists.

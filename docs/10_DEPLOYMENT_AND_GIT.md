# Deployment, authorization and Git publication

**Nothing in this delivery was pushed anywhere. No remote was contacted. No
branch was created. No commit was made.**

---

## 1. Authorization status

| Item | Status |
|---|---|
| Intended remote | `https://github.com/cmri4902/CMRI_model` (per the researcher's instruction) — **not** `Heart_projectScripts` |
| CMRI authorization to publish | **NOT OBTAINED** — required before any push |
| Content clearance for the material below | **NOT OBTAINED** |
| Write access to the destination | **NOT VERIFIED.** The brief's own read-only audit found `Heart_projectScripts` is **public** and the available GitHub connection has **no push permission** |
| AI-use disclosure | follow CMRI's required practice; see §6 |

**If the destination is public, the material in §3 must not go to it.** Request
an approved private or internal remote instead. Do not use a personal
repository as a workaround.

## 2. Repository shape

Audited by `tools/repo_audit.py`. Current state:

| | |
|---|---|
| working tree | 507 files, **286 MiB** |
| would be staged by `git add -A` | **3.7 MiB** |
| tracked restricted artifacts | **0** |
| restricted files not covered by `.gitignore` | **0** |

**Nothing was deleted to achieve this.** Every research output stays in the
working directory and on the HPC; it is simply not tracked.

Excluded by `.gitignore`: all `runs/` at any depth, checkpoints and weight
files, LMDBs, `.npy`/`.npz` arrays, archives and raw datasets, logs and
TensorBoard events, caches and temporaries, credential-shaped files, the
evidence and figure trees, the chemistry input workbook and LNPDB tables, and
executed notebooks whose size comes from embedded outputs.

### Notebooks

Executed notebooks are preserved locally and excluded from the clone; their
**cleared, output-free copies** under `publication/notebooks_source/` carry
the same code and *are* tracked. Regenerate and verify with:

```bash
python tools/strip_notebook_outputs.py
python tools/strip_notebook_outputs.py --verify
```

The tool reports every internal absolute path still present in notebook
**code** (it does not rewrite research code) so a reviewer can decide before
publication.

## 3. Material that needs clearance before it can be published

* `validation/evidence/**` — unpublished LNPDB, Ugi and general results
* `validation/figures_for_slides/**`, `summary_figures/**` — unpublished figures
* executed notebook outputs — results, internal paths, one stack trace
* `model/pretrain/lipid_library/inputs/` — the LUMI-lab-derived building-block
  workbook (third-party licence)
* `HEART_LNPDB_Adapter/prepared/` and any `LNPDB*.csv` — third-party data
* internal HPC paths throughout the code, even in cleared notebooks

The first five are already ignored. The last is inherent to research code and
is the main judgement call for the content review.

## 4. The untracking trap

**Adding a path to `.gitignore` does not untrack a file git already tracks,
and does not remove it from history.** A restricted file that reached any
commit ships with every clone forever.

`tools/repo_audit.py` distinguishes three cases and exits accordingly:

| Exit | Meaning | What to do |
|---|---|---|
| 0 | nothing restricted is tracked | proceed to review |
| 1 | restricted files are **tracked** | `git rm --cached` each one (the tool prints the exact commands), commit, re-audit |
| 2 | a restricted file is **already in history** | **publication blocker.** `git rm` does not help. Requires `git filter-repo` or recreating the repository from a clean tree. Escalate; do not "fix" it with a follow-up commit |

Run it **after every `git add`**, not just once.

## 5. Suggested sequence, once authorized

```bash
cd /home/ypan/heart_liver/model_train/CMRI_model

python tools/repo_audit.py --strict --json-out reports/repo_audit.json
python tools/naming_audit.py --strict
python tools/strip_notebook_outputs.py --verify
python tools/verify_checkpoint_compatibility.py            # full, not --static

git init && git add -A
python tools/repo_audit.py --strict                        # MUST be exit 0
git status --short | head -50
git diff --cached --stat
```

Only then, and only with written CMRI approval naming the destination and its
visibility:

```bash
git checkout -b feature/pi-evaluation-continual
git commit                                                 # with required attribution
git remote add origin <APPROVED REMOTE>
git push -u origin feature/pi-evaluation-continual         # NEVER --force
```

Rules that do not bend: never force-push, never overwrite an existing branch,
never replace unrelated files in an existing repository, and never put a
secret in a file or a command. If approval is unavailable, deliver the local
tree or a ZIP plus these instructions — which is what this delivery is.

## 6. Attribution and disclosure

AI involvement in this revision is not concealed. Follow CMRI's required
disclosure and commit-attribution practice for AI-assisted work; do not
rewrite authorship to evade policy. Upstream licences and notices are
preserved unchanged: `model/unimol/LICENSE.Uni-Mol`,
`model/unimol/LICENSE.LUMI-lab`, `model/unimol/THIRD_PARTY_NOTICES.md`, and
the per-file source headers crediting Uni-Mol (MIT, DP Technology) and
LUMI-lab (GPL-3.0, commit `611e02b`).

**Note the licence asymmetry:** `model/unimol/` carries LUMI-lab-derived
code under GPL-3.0 alongside Uni-Mol code under MIT. Confirm the licence
CMRI_model is published under is compatible with both **before** publishing.

## 7. Two roots in one repository

This delivery keeps `heart-molecular-pretraining/` and `validation/` as
siblings under one root, matching the required HPC layout
`/home/ypan/heart_liver/model_train/CMRI_model/`. A clone therefore
reproduces the deployment directly:

```bash
git clone <APPROVED REMOTE> /home/ypan/heart_liver/model_train/CMRI_model
cd /home/ypan/heart_liver/model_train/CMRI_model
python tools/cmri_model_paths.py --check
```

If CMRI prefers two repositories, agree the layout and the test-clone commands
**before** publication, because the validation scripts resolve the source
checkout as a sibling.

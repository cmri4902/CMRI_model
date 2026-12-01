# CMRI_model naming audit

The official project and model family name is **`CMRI_model`**. The rename
applies to **user-facing** things and to **new** things. It deliberately does
**not** apply to identifiers that trained checkpoints, recorded run
provenance and the Uni-Core resume contract depend on.

Automated by `tools/naming_audit.py`. Current result: **PASS — 0 failures,
0 advisories** (with `--strict`).

```bash
cd <CMRI_model> && python tools/naming_audit.py --strict
```

---

## 1. Renamed or new (user-facing)

### Production entry points

Each new name is a **wrapper that `exec`s the historical engine unchanged**.

| CMRI_model name | Engine it delegates to | Engine status |
|---|---|---|
| `pretrain_cmri_model-h200.sh` | `pretrain_heart-h200.sh` | PROTECTED, byte-identical |
| `pretrain_cmri_model.sh` | `pretrain_heart.sh` | PROTECTED, byte-identical |
| `pretrain_cmri_model_smoke.sh` | `pretrain_smoke.sh` | PROTECTED, byte-identical |
| `check_cmri_model_env.sh` | `check_heart_env.sh` | PROTECTED, byte-identical |
| `continual_pretrain_cmri_model-h200.sh` | `continual_pretrain_heart-h200.sh` | modifiable; additively parameterised |
| `bin/cmri_model` | the same `heart_v2` package as `bin/heart` | `bin/heart` retained as an alias |

New, with no historical counterpart:

* `continual_virtual_only.sh` — arm A entry point
* `continual_virtual_lnpdb.sh` — arm B entry point
* `cmri_model_arm_lib.sh` — shared arm setup

**Why wrappers and not renames.** The five protected scripts are listed in
`config/general_baseline_manifest.json` as general-pretraining baseline files.
Renaming any of them makes the baseline-integrity check report a *missing*
protected file, which would be a real regression, not a cosmetic one. Putting
the CMRI_model name **in front of** the engine gives operators and
documentation the new name while the integrity contract, the recorded
provenance of completed runs and every historical command keep working.

Each wrapper carries an **identical `#SBATCH` resource block** to its engine —
only the job name differs — so submitting either path requests exactly the
same allocation. Asserted by
`test_wrapper_sbatch_block_matches_its_engine_except_the_job_name`.

### Slurm job names

Renamed in `config/heart_v2.yaml` **and** the matching script headers in
lockstep, so `heart_v2.slurm.header_mismatches()` still passes (verified by
`test_config_is_valid_and_every_sbatch_header_equals_its_profile`):

`cmri-model-lipid-01-bb`, `cmri-model-lipid-02-enum`,
`cmri-model-lipid-03-dedup`, `cmri-model-lipid-03b-part`,
`cmri-model-lipid-04-pool`, `cmri-model-lipid-04-conf`,
`cmri-model-lipid-05-final`, `cmri-model-lipid-06-verify`,
`cmri-model-h200-continual`, `cmri-model-cuda-check`,
`cmri-model-lnpdb-3d`, plus the wrappers' `cmri-model-h200-full`,
`cmri-model-pretrain-full`, `cmri-model-smoke-test`.

The arms pass `--job-name` on the sbatch command line, so their jobs appear as
`CMRI_model-continual-ugi` and `CMRI_model-continual-ugi-lnpdb`.

### Names, run names and output roots

| Kind | Value |
|---|---|
| model display names | `CMRI_model-General`, `CMRI_model-Ugi`, `CMRI_model-Ugi-LNPDB` |
| new run names | `CMRI_model-continual-ugi`, `CMRI_model-continual-ugi-lnpdb` |
| deployment root | `/home/ypan/heart_liver/model_train/CMRI_model/` |
| training outputs | `/project/yli4/ypan/runs/h200/CMRI_model/` |
| evaluation outputs | `/project/yli4/ypan/heart_evaluation/CMRI_model/` |
| new task id | `unimol_contrastive_lipid_sources` (an **addition**) |

New documentation, notebooks, figure titles and figure labels all use
`CMRI_model`.

---

## 2. Deliberately NOT renamed

| Kept as-is | Why renaming would break something |
|---|---|
| task ids `unimol_contrastive`, `unimol_contrastive_continual`, `unimol_contrastive_pilot` | recorded in every checkpoint's `args`; `tasks.setup_task(cfg)` looks the name up by string. Renaming breaks every resume and every historical checkpoint load — it is literally the Task 6 bug class |
| model / arch / loss ids, class `UniMolModelContrastive` | same lookup-by-string contract |
| Python packages `unimol`, `heart_v2` | imported by name from job scripts and `--user-dir`; recorded in run provenance |
| `checkpoint_best.pt`, run name `heart-h200-b448-v1`, and the full checkpoint path | the checkpoint was not renamed and is **not** retrained because the project was. It stays on Project, read-only, and is never copied into the repository |
| `heart-pilot-a-pilot`, `heart-pilot-b-pilot`, job name `heart-pilot` | historical pilot labels; relabelling detaches finished runs from the evidence that cites them |
| job names `heart-h200-full`, `heart-pretrain-full`, `heart-smoke-test`, `heart-ugi-P1-auto`, `heart-ugi-p1` | job names of completed work, in Slurm accounting records |
| the five protected launcher filenames and `heart_lib.sh` | protected by `config/general_baseline_manifest.json`; `heart_lib.sh` is internal infrastructure sourced by path, not a user-facing entry point |
| `HEART_*` environment variables | the engine launcher's documented contract; recorded in run provenance and in every historical command note |
| conda environment `heart_gpu` | renaming breaks every recorded command and the pinned Uni-Core install |
| historical HPC data and run paths | read-only; other work depends on them |
| `config/heart_v2.yaml` filename, `HEART_V2_CONFIG` | read by the `heart_v2` package and by `bin/heart`; the new CMRI_model path contract lives alongside it in `config/cmri_model_paths.yaml` |

`unimol_contrastive_lipid_sources` is an **addition, not a replacement**,
asserted by `tools/verify_checkpoint_compatibility.py`, which also confirms
the architecture constants and the strict state-dict load for every task.

---

## 3. What the audit tool checks

1. **Required CMRI_model files exist** — 21 paths, including every new entry
   point, the sampler, the new task, the preflight tools, the path contract
   and `.gitignore`.
2. **Protected historical files still exist, unrenamed** — 16 paths.
3. **Required new names appear somewhere** — the three display names, the two
   run names, the three new roots, the new task id.
4. **Protected identifiers are still present** — the registry ids, the model
   class, the historical run and checkpoint names, `heart_gpu`, `heart_v2`,
   and the historical data/checkpoint paths.
5. **Slurm job names** — every `#SBATCH --job-name=` and every YAML
   `job_name:` must start with `cmri-model`, or be on the explicit historical
   allow-list, which is documented in the tool with the reason.
6. **Advisory** — any `HEART`/`heart` mention in a new or revised file that is
   not one of the legitimate contexts above (the env-var contract, a package
   name, a historical path, or an explicit lineage reference such as
   "HEART/LUMI" or "the HEART convention").

Adding a new launcher without a `cmri-model` job name fails the audit. The
historical allow-list is matched **by exact name**, never by widening a rule.

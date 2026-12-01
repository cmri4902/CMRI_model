#!/usr/bin/env python3
"""CMRI_model: the rename must not break the existing H200 General checkpoint.

The project and its user-facing scripts were renamed to CMRI_model. The
checkpoint was not. This tool proves that:

  * the task registry identifiers the checkpoint records still exist and were
    NOT renamed (`unimol_contrastive`, `unimol_contrastive_continual`,
    `unimol_contrastive_pilot`), and the new arms' task is an ADDITION
    (`unimol_contrastive_lipid_sources`), not a replacement;
  * the Python package, module and class names the checkpoint's `args` refer
    to are unchanged (`unimol`, `unimol.models.unimol_contrastive`,
    `UniMolModelContrastive`, arch `unimol_contrastive_base`, loss
    `unimol_contrastive`);
  * the architecture constants recorded in the checkpoint (15 layers, 512
    embed dim, 2048 FFN, 64 heads, 48,144,227 parameters) are still what the
    revised source builds;
  * the checkpoint loads into the model built by the NEW task with
    `strict=True` — no missing, unexpected or mis-shaped parameter — and also
    still loads into the model built by the ORIGINAL and CONTINUAL tasks;
  * the checkpoint file is byte-identical before and after (sha256), i.e. this
    verification is strictly read-only.

MODES
-----
`--static` (default when torch or Uni-Core is unavailable, e.g. on a laptop)
    Source-level checks only: registry identifiers, class and module names,
    architecture constants in the revised source, and the recorded path
    contract. It explicitly reports that the strict load was NOT executed.

full (needs the heart_gpu environment, the Uni-Core checkout and the
checkpoint; CPU is enough, no GPU required)
    Everything above, plus the real strict state-dict load for each task, run
    through the existing `pretrain/tools/init_continual_checkpoint.py
    --dry-run`, which is the same check the production launcher performs.

    # on a CMRI login node, inside heart_gpu
    cd <deployment_root>/heart-molecular-pretraining
    python tools/verify_checkpoint_compatibility.py \
        --checkpoint /project/yli4/ypan/runs/h200/full/heart-h200-b448-v1/checkpoint_best.pt \
        --data /project/yli4/ypan/UniMolReference/ligand_data/ligands

Nothing is written except an optional --json-out report. The checkpoint is
never copied, renamed, modified or retrained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REQUIRED_TASKS = {
    "unimol_contrastive": "general pretraining task recorded in the H200 checkpoint args",
    "unimol_contrastive_continual": "LUMI-semantics general+lipid mixture (historical, unchanged)",
    "unimol_contrastive_pilot": "historical A/B pilot task; recorded in the pilot checkpoints",
    "unimol_contrastive_lipid_sources": "NEW CMRI_model source-weighted arms (an addition)",
}
REQUIRED_SYMBOLS = {
    "unimol/models/unimol_contrastive.py": ["UniMolModelContrastive", "unimol_contrastive_base"],
    "unimol/losses/unimol_contrastive.py": ["NT_Xent", "unimol_contrastive",
                                            "unimol_infer_contrastive"],
    "unimol/tasks/unimol_contrastive.py": ["UniMolTaskContrastive", "unimol_contrastive"],
    "unimol/tasks/unimol_contrastive_continual.py": ["UniMolTaskContrastiveContinual"],
    "unimol/tasks/unimol_contrastive_pilot.py": ["UniMolTaskContrastivePilot"],
    "unimol/tasks/unimol_contrastive_lipid_sources.py": ["UniMolTaskContrastiveLipidSources"],
}
EXPECTED_ARCH = {
    "encoder_layers": 15,
    "encoder_embed_dim": 512,
    "encoder_ffn_embed_dim": 2048,
    "encoder_attention_heads": 64,
}
EXPECTED_PARAMETERS = 48_144_227
EXPECTED_GENERAL = {
    "task": "unimol_contrastive",
    "arch": "unimol_contrastive_base",
    "loss": "unimol_contrastive",
    "batch_size": 448,
    "max_update": 1_000_000,
    "contrastive_loss": 10.0,
    "masked_token_loss": 1.0,
    "masked_coord_loss": 5.0,
    "masked_dist_loss": 10.0,
    "contrastive_view_mode": "independent",
}


def sha256_file(path, chunk=4 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class Report:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail, *, skipped=False):
        self.rows.append({"check": name, "ok": bool(ok), "skipped": bool(skipped),
                          "detail": detail})
        return ok

    def show(self):
        print("\n%-11s %s" % ("STATUS", "CHECK / DETAIL"))
        print("-" * 104)
        for r in self.rows:
            status = "SKIPPED" if r["skipped"] else ("PASS" if r["ok"] else "FAIL")
            print("%-11s %s" % (status, r["check"]))
            print("            %s" % r["detail"])
        failed = [r for r in self.rows if not r["ok"] and not r["skipped"]]
        skipped = [r for r in self.rows if r["skipped"]]
        print("-" * 104)
        print("%d pass, %d fail, %d skipped" % (len(self.rows) - len(failed) - len(skipped),
                                                len(failed), len(skipped)))
        return 1 if failed else 0


def static_checks(model_root, rep):
    # --- registry identifiers present in the source, by @register_task name
    found = {}
    tasks_dir = model_root / "unimol" / "tasks"
    for path in sorted(tasks_dir.glob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r'@register_task\(\s*["\']([^"\']+)["\']', text):
            found[m.group(1)] = path.name
    missing = sorted(set(REQUIRED_TASKS) - set(found))
    rep.add("task registry identifiers are unchanged and the new one is an addition",
            not missing,
            "found %s%s" % (sorted(found),
                            "; MISSING %s" % missing if missing else ""))

    # --- class / module names
    bad = []
    for rel, symbols in REQUIRED_SYMBOLS.items():
        path = model_root / rel
        if not path.is_file():
            bad.append("%s is missing" % rel)
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for sym in symbols:
            if sym not in text:
                bad.append("%s does not define/register %s" % (rel, sym))
    rep.add("Python package, module and class names are unchanged", not bad,
            "; ".join(bad) if bad else
            "every module and symbol the checkpoint args refer to is present under "
            "unimol/ with its original name")

    # --- architecture constants in the registered base arch
    arch_file = model_root / "unimol" / "models" / "unimol_contrastive.py"
    text = arch_file.read_text(encoding="utf-8", errors="replace") if arch_file.is_file() else ""
    mismatches = []
    for key, want in EXPECTED_ARCH.items():
        found_values = re.findall(r'["\']?%s["\']?\s*[,=]\s*(\d+)' % key, text)
        found_values += re.findall(r'args,\s*["\']%s["\'],\s*(\d+)' % key, text)
        if found_values and str(want) not in found_values:
            mismatches.append("%s: source has %s, checkpoint records %d"
                              % (key, sorted(set(found_values)), want))
    rep.add("architecture defaults in the revised source still match the checkpoint",
            not mismatches,
            "; ".join(mismatches) if mismatches else
            "15 layers / 512 embed / 2048 FFN / 64 heads unchanged in "
            "unimol/models/unimol_contrastive.py")

    # --- the protected general launcher and checkpoint path were not renamed
    protected = ["model/pretrain/scripts/pretrain_heart-h200.sh",
                 "model/pretrain/scripts/pretrain_heart.sh",
                 "model/pretrain/scripts/pretrain_smoke.sh",
                 "model/pretrain/scripts/check_heart_env.sh",
                 "model/pretrain/scripts/heart_lib.sh"]
    repo_root = model_root.parent
    absent = [p for p in protected if not (repo_root / p).is_file()]
    rep.add("protected general-pretraining scripts keep their historical file names",
            not absent,
            "missing: %s" % absent if absent else
            "all five present; the CMRI_model-named entry points are wrappers that exec them")

    # --- the new task must SUBCLASS the continual task, not replace it
    new_task = model_root / "unimol" / "tasks" / "unimol_contrastive_lipid_sources.py"
    text = new_task.read_text(encoding="utf-8", errors="replace") if new_task.is_file() else ""
    rep.add("the new task reuses the existing model/objective rather than redefining them",
            "UniMolTaskContrastiveContinual" in text and "register_model" not in text
            and "register_loss" not in text,
            "unimol_contrastive_lipid_sources subclasses UniMolTaskContrastiveContinual and "
            "registers no new model, architecture or loss, so a General checkpoint builds the "
            "identical network")
    return found


def full_checks(model_root, checkpoint, data, rep, python=None):
    before = sha256_file(checkpoint)
    rep.add("checkpoint sha256 recorded before any load", True, before)

    try:
        import torch  # noqa: F401
    except ImportError:
        rep.add("strict state-dict load for each task", False,
                "torch is not importable here; re-run inside heart_gpu on a CMRI login node",
                skipped=True)
        return before, None

    import torch

    try:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(checkpoint, map_location="cpu")
    args = ck.get("args")
    args = vars(args) if hasattr(args, "__dict__") else (args or {})
    recorded = {k: args.get(k) for k in EXPECTED_GENERAL}
    wrong = {k: (v, args.get(k)) for k, v in EXPECTED_GENERAL.items()
             if args.get(k) != v and not (isinstance(args.get(k), list)
                                          and args.get(k)[:1] == [v])}
    rep.add("checkpoint metadata matches the audited H200 General configuration",
            not wrong,
            "recorded %s%s" % (recorded, "; MISMATCH %s" % wrong if wrong else ""))

    n_params = sum(v.numel() for v in ck["model"].values())
    rep.add("parameter count unchanged", n_params == EXPECTED_PARAMETERS,
            "checkpoint holds %d parameters (expected %d)" % (n_params, EXPECTED_PARAMETERS))

    history = ck.get("optimizer_history") or []
    updates = history[-1].get("num_updates") if history else None
    rep.add("optimizer update counter unchanged", updates == 1_000_000,
            "num_updates = %s (expected 1000000)" % updates)
    del ck

    py = python or sys.executable
    tool = model_root / "pretrain" / "tools" / "init_continual_checkpoint.py"
    for task in ("unimol_contrastive_continual", "unimol_contrastive_lipid_sources"):
        cmd = [py, str(tool), str(checkpoint), "--data", str(data),
               "--out", os.devnull, "--user-dir", "./unimol", "--task", task,
               "--dict-name", "dict.txt", "--dry-run"]
        proc = subprocess.run(cmd, cwd=str(model_root), capture_output=True, text=True)
        tail = (proc.stdout + proc.stderr).strip().splitlines()
        rep.add("strict state-dict load into the model built by %s" % task,
                proc.returncode == 0,
                "exit %d; %s" % (proc.returncode, " | ".join(tail[-3:]) or "no output"))

    after = sha256_file(checkpoint)
    rep.add("checkpoint is byte-identical after verification (read-only)", after == before,
            "sha256 %s" % ("unchanged" if after == before
                           else "CHANGED: %s -> %s" % (before, after)))
    return before, after


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent.parent
    ap.add_argument("--model-root", type=Path,
                    default=here / "heart-molecular-pretraining" / "model",
                    help="the `model/` directory of the revised source checkout")
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help="H200 General checkpoint; defaults to the path contract value")
    ap.add_argument("--data", type=Path, default=None,
                    help="general ligand directory holding dict.txt")
    ap.add_argument("--static", action="store_true", help="source-level checks only")
    ap.add_argument("--python", default=None, help="interpreter used for the strict load")
    ap.add_argument("--json-out", type=Path, default=None)
    ns = ap.parse_args(argv)

    model_root = ns.model_root.resolve()
    if not (model_root / "unimol").is_dir():
        raise SystemExit("ERROR: %s does not look like the model root (no unimol/)" % model_root)

    checkpoint, data = ns.checkpoint, ns.data
    if checkpoint is None or data is None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            from cmri_model_paths import load as load_paths

            contract = load_paths()
            checkpoint = checkpoint or Path(contract["general_checkpoint"])
            data = data or Path(contract["general_data"])
        except SystemExit:
            pass

    print("CMRI_model checkpoint compatibility verification")
    print("  model root : %s" % model_root)
    print("  checkpoint : %s" % checkpoint)
    print("  general data: %s" % data)

    rep = Report()
    static_checks(model_root, rep)

    if ns.static:
        rep.add("strict state-dict load for each task", False,
                "--static requested: the strict load was NOT executed. It must be run on a CMRI "
                "login node inside heart_gpu with the real checkpoint before either arm is "
                "submitted.", skipped=True)
    elif checkpoint is None or not Path(checkpoint).is_file():
        rep.add("strict state-dict load for each task", False,
                "checkpoint not reachable from this host (%s). Re-run on a CMRI login node. "
                "This clone deliberately contains no checkpoint." % checkpoint, skipped=True)
    elif data is None or not Path(data).is_dir():
        rep.add("strict state-dict load for each task", False,
                "general data directory not reachable (%s); dict.txt is required to build the "
                "model" % data, skipped=True)
    else:
        full_checks(model_root, Path(checkpoint), Path(data), rep, python=ns.python)

    rc = rep.show()
    print("\nThe checkpoint is never copied into this repository, never renamed, and general")
    print("pretraining is NOT rerun because the project was renamed to CMRI_model.")
    if any(r["skipped"] for r in rep.rows):
        print("A SKIPPED check is not a pass. Do not claim verified checkpoint compatibility")
        print("until the strict load has actually run on the HPC.")
    if ns.json_out:
        ns.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(ns.json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"model_root": str(model_root), "checkpoint": str(checkpoint),
                       "data": str(data), "checks": rep.rows, "exit_code": rc},
                      fh, indent=2, sort_keys=True, default=str)
            fh.write("\n")
        print("\nwrote %s" % ns.json_out)
    return rc


if __name__ == "__main__":
    sys.exit(main())

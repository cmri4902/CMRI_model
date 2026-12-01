#!/usr/bin/env python3
"""CMRI_model Task 6 — explicit source resolution and task-registry preflight.

THE FAILURE THIS REPLACES
-------------------------
`CMRI_Model_AB_comparison.ipynb` died at

    KeyError: 'unimol_contrastive_pilot'

inside `chemistry_tests.generate_external_embeddings`, which does

    import unimol
    from unicore import tasks
    cfg = checkpoint["args"]                 # task == 'unimol_contrastive_pilot'
    task = tasks.setup_task(cfg)             # -> TASK_REGISTRY[cfg.task]  KeyError

ROOT CAUSE (verified against the snapshots, not guessed)
    The notebook picked its source checkout with a silent fallback chain whose
    FIRST entry was `heart-molecular-pretraining-v2`:

        REPO = next((x for x in [HOME/'heart-molecular-pretraining-v2', ...]
                     if (x/'model/unimol/tasks/unimol_contrastive.py').is_file()),
                    HOME/'heart-molecular-pretraining-v2')

    The `-v2` checkout is the ROLLBACK source (PROJECT_PATH_AUDIT.md, Nov 16:
    the no-suffix directory is active, `-v2` is rollback). It predates
    `unimol/tasks/unimol_contrastive_pilot.py`, so `unimol.tasks`'s
    auto-import loop never registered the pilot task, and the lookup of the
    task name the PILOT CHECKPOINT records failed.

    The fallback's test -- "does unimol_contrastive.py exist?" -- is satisfied
    by BOTH checkouts, so it could never distinguish them. The notebook's
    General-checkpoint cells worked (task `unimol_contrastive` exists in both)
    and only the pilot cells failed, which is why the error appeared late, in
    section 6.

THE FIX, IN THREE PARTS
    1. `resolve_source()` takes an EXPLICIT source checkout. No candidate
       list, no silent fallback, no `-v2` preference. A missing or ambiguous
       configuration raises; it never guesses.
    2. `check_task_registry()` imports the user module exactly as
       `unicore-train --user-dir ./unimol` does and verifies that every task
       name the checkpoints record is registered BEFORE any evaluation runs,
       listing what IS registered when one is missing. The failure now
       happens in the first cell with an actionable message instead of two
       hours later inside a chemistry benchmark.
    3. `required_tasks_for()` reads the task name out of each checkpoint's
       args, so the preflight checks the tasks this particular comparison
       needs rather than a hardcoded list.

WHAT IT MUST NOT DO (and does not)
    * substitute a different task for a missing one -- the pilot checkpoints
      were trained with `unimol_contrastive_pilot` and must be evaluated with
      the model that task builds;
    * fall back to another checkout;
    * modify, relabel or re-run the historical pilots.

Importing this module needs only the standard library. torch and Uni-Core are
imported lazily, inside the functions that need them, so the configuration
checks run on a login node or a laptop.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROLLBACK_MARKERS = ("heart-molecular-pretraining-v2",)
REQUIRED_SOURCE_FILES = (
    "model/unimol/__init__.py",
    "model/unimol/tasks/unimol_contrastive.py",
    "model/unimol/models/unimol_contrastive.py",
    "model/unimol/losses/unimol_contrastive.py",
)


class SourceConfigError(RuntimeError):
    """Raised instead of silently continuing with the wrong source."""


def resolve_source(checkout, *, unicore=None, allow_rollback=False):
    """Validate ONE explicit source checkout. No fallback, no candidate list.

    Parameters
    ----------
    checkout : path to the revised CMRI_model source checkout, i.e. the
        directory that CONTAINS `model/unimol`. Required.
    unicore : the pinned Uni-Core checkout, if it is not already installed.
    allow_rollback : accept a `-v2` rollback checkout. Default False, because
        the rollback tree is exactly what caused the historical failure.

    Returns a dict describing the resolved source.
    """
    if not checkout:
        raise SourceConfigError(
            "no source checkout given. Set it EXPLICITLY, for example\n"
            "    CMRI_SOURCE_CHECKOUT=/home/ypan/heart_liver/model_train/CMRI_model/"
            "heart-molecular-pretraining\n"
            "The historical notebook guessed from a candidate list whose first entry was the "
            "-v2 ROLLBACK checkout, which is why unimol_contrastive_pilot was not registered.")
    root = Path(checkout).expanduser().resolve()
    if not root.is_dir():
        raise SourceConfigError("source checkout does not exist: %s" % root)
    missing = [rel for rel in REQUIRED_SOURCE_FILES if not (root / rel).is_file()]
    if missing:
        raise SourceConfigError(
            "%s is not a usable source checkout; missing %s" % (root, missing))
    if not allow_rollback:
        for marker in ROLLBACK_MARKERS:
            if root.name == marker or marker in root.parts:
                raise SourceConfigError(
                    "%s is the ROLLBACK checkout (%s). PROJECT_PATH_AUDIT.md records the "
                    "no-suffix directory as active and -v2 as rollback; the rollback tree does "
                    "not contain the later HPC changes, including "
                    "unimol/tasks/unimol_contrastive_pilot.py. Point at the revised CMRI_model "
                    "checkout, or pass allow_rollback=True and say in the report why a rollback "
                    "tree was used." % (root, marker))
    model_root = root / "model"
    user_dir = model_root / "unimol"
    tasks_present = sorted(p.name for p in (user_dir / "tasks").glob("*.py")
                           if not p.name.startswith("_"))
    out = {
        "source_checkout": str(root),
        "model_root": str(model_root),
        "user_dir": str(user_dir),
        "task_modules_present": tasks_present,
        "unicore": str(Path(unicore).expanduser().resolve()) if unicore else None,
        "is_rollback_checkout": any(m in root.parts or root.name == m
                                    for m in ROLLBACK_MARKERS),
    }
    if out["unicore"] and not Path(out["unicore"]).is_dir():
        raise SourceConfigError("Uni-Core checkout does not exist: %s" % out["unicore"])
    return out


def install_import_path(resolved):
    """Put the resolved source (and Uni-Core) on sys.path, model root FIRST.

    Mirrors `cd <model root> && unicore-train --user-dir ./unimol`. After
    this, `import unimol` resolves inside the explicit checkout. If a
    DIFFERENT `unimol` was already imported in this kernel, that is reported
    rather than silently tolerated: the import is cached and the wrong code
    would run.
    """
    already = sys.modules.get("unimol")
    if already is not None:
        current = Path(already.__file__).resolve().parent
        wanted = Path(resolved["user_dir"]).resolve()
        if current != wanted:
            raise SourceConfigError(
                "`unimol` is already imported in this kernel from\n    %s\nbut the configured "
                "source is\n    %s\nPython caches imports, so the evaluation would silently run "
                "the other checkout's code. RESTART THE KERNEL and run this cell first."
                % (current, wanted))
    for path in (resolved["unicore"], resolved["model_root"]):
        if path and path not in sys.path:
            sys.path.insert(0, path)
    return resolved


def required_tasks_for(checkpoints, *, torch_load=None):
    """{label: task name} read out of each checkpoint's recorded args.

    The comparison needs exactly the tasks its own checkpoints were trained
    with. Reading them makes the preflight correct for whatever is being
    compared instead of assuming the historical set.
    """
    if torch_load is None:
        import torch

        def torch_load(path):
            try:
                return torch.load(path, map_location="cpu", weights_only=False)
            except TypeError:
                return torch.load(path, map_location="cpu")

    out = {}
    for label, path in checkpoints.items():
        path = Path(path)
        if not path.is_file():
            out[label] = None
            continue
        ck = torch_load(str(path))
        args = ck.get("args")
        args = vars(args) if hasattr(args, "__dict__") else (args or {})
        out[label] = args.get("task")
        del ck
    return out


def check_task_registry(resolved, required_tasks, *, strict=True):
    """Verify every required task is registered, BEFORE any evaluation runs.

    Returns a report. With ``strict`` (the default) a missing task raises
    SourceConfigError naming what is registered and what to do, instead of
    letting `tasks.setup_task(cfg)` raise a bare KeyError deep inside a
    chemistry benchmark two hours later.
    """
    install_import_path(resolved)
    from types import SimpleNamespace

    from unicore import utils
    from unicore.losses import CRITERION_REGISTRY
    from unicore.models import ARCH_MODEL_REGISTRY, MODEL_REGISTRY
    from unicore.tasks import TASK_REGISTRY

    utils.import_user_module(SimpleNamespace(user_dir=resolved["user_dir"]))
    import unimol

    resolved_dir = Path(unimol.__file__).resolve().parent
    if resolved_dir != Path(resolved["user_dir"]).resolve():
        raise SourceConfigError(
            "`unimol` resolved to %s, not the configured %s. Restart the kernel."
            % (resolved_dir, resolved["user_dir"]))

    wanted = sorted({t for t in required_tasks.values() if t})
    registered = sorted(TASK_REGISTRY)
    missing = [t for t in wanted if t not in TASK_REGISTRY]
    report = {
        "unimol_package": str(resolved_dir),
        "required_tasks": dict(required_tasks),
        "registered_tasks": registered,
        "missing_tasks": missing,
        "registered_models": sorted(MODEL_REGISTRY),
        "registered_archs": sorted(ARCH_MODEL_REGISTRY),
        "registered_losses": sorted(CRITERION_REGISTRY),
        "ok": not missing,
    }
    if missing and strict:
        raise SourceConfigError(
            "task(s) %s are NOT registered by %s.\n"
            "Registered tasks: %s\n"
            "This is the historical `KeyError: 'unimol_contrastive_pilot'`. The checkpoint "
            "records the task it was trained with, and the model must be rebuilt with THAT "
            "task -- never substituted with another one. Point the configuration at a source "
            "checkout that contains unimol/tasks/<task>.py (the revised CMRI_model checkout "
            "does), and restart the kernel so the import is not cached."
            % (missing, resolved_dir, registered))
    return report


def preflight(checkout, checkpoints, *, unicore=None, allow_rollback=False, strict=True,
              report_path=None):
    """resolve -> import -> registry check, in one call, with a saved report."""
    resolved = resolve_source(checkout, unicore=unicore, allow_rollback=allow_rollback)
    required = required_tasks_for(checkpoints)
    report = check_task_registry(resolved, required, strict=strict)
    report["source"] = resolved
    report["checkpoints"] = {k: str(v) for k, v in checkpoints.items()}
    if report_path:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, indent=2, sort_keys=True, default=str)
            fh.write("\n")
    return report


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="CMRI_model source + task-registry preflight")
    ap.add_argument("--checkout", default=os.environ.get("CMRI_SOURCE_CHECKOUT"),
                    help="EXPLICIT source checkout (no fallback)")
    ap.add_argument("--unicore", default=os.environ.get("CMRI_UNICORE_SRC"))
    ap.add_argument("--checkpoint", action="append", default=[], metavar="LABEL=PATH")
    ap.add_argument("--allow-rollback", action="store_true")
    ap.add_argument("--report", default=None)
    ns = ap.parse_args(argv)

    checkpoints = {}
    for spec in ns.checkpoint:
        if "=" not in spec:
            raise SystemExit("ERROR: --checkpoint must be LABEL=PATH, got %r" % spec)
        label, path = spec.split("=", 1)
        checkpoints[label] = path
    try:
        if not checkpoints:
            resolved = resolve_source(ns.checkout, unicore=ns.unicore,
                                      allow_rollback=ns.allow_rollback)
            print(json.dumps(resolved, indent=2, sort_keys=True))
            print("\nSource configuration OK. Pass --checkpoint LABEL=PATH to also run the "
                  "task-registry preflight (needs torch and Uni-Core).")
            return 0
        report = preflight(ns.checkout, checkpoints, unicore=ns.unicore,
                           allow_rollback=ns.allow_rollback, report_path=ns.report)
        print(json.dumps({k: v for k, v in report.items()
                          if k in ("required_tasks", "missing_tasks", "ok", "unimol_package")},
                         indent=2, sort_keys=True))
        return 0 if report["ok"] else 1
    except SourceConfigError as exc:
        print("SOURCE CONFIGURATION ERROR\n%s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

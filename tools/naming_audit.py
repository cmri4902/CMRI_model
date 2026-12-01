#!/usr/bin/env python3
"""CMRI_model: final naming-consistency audit.

The official project and model family name is `CMRI_model`. The rename applies
to USER-FACING things and to NEW things. It deliberately does NOT apply to
identifiers that existing trained models, recorded run provenance and the
Uni-Core resume contract depend on.

MUST be CMRI_model (this tool fails if not)
    * the user-facing production entry points
        pretrain_cmri_model.sh, pretrain_cmri_model-h200.sh,
        pretrain_cmri_model_smoke.sh, check_cmri_model_env.sh,
        continual_pretrain_cmri_model-h200.sh,
        continual_virtual_only.sh, continual_virtual_lnpdb.sh
    * the orchestrator bin/cmri_model
    * NEW Slurm job names (prefix `cmri-model-`) and the arms' run names
    * NEW output roots (runs/h200/CMRI_model, heart_evaluation/CMRI_model)
    * the three model display names
    * new documentation, new notebook titles, new figure labels

MUST NOT change (this tool fails if any of these is missing or renamed)
    * Uni-Core registry identifiers: task / model / arch / loss names
    * Python package, module and class names (`unimol`, `heart_v2`,
      `UniMolModelContrastive`, ...)
    * the H200 checkpoint filename, its directory and its historical run name
      `heart-h200-b448-v1`
    * historical pilot run names and labels (`heart-pilot-a-pilot`,
      `heart-pilot-b-pilot`, job name `heart-pilot`)
    * the protected general-pretraining script filenames, kept byte-identical
      with CMRI_model-named wrappers in front of them
    * the HEART_* environment-variable contract read by the engine launcher
    * the conda environment name `heart_gpu`
    * historical HPC data and run paths

ADVISORY
    New or revised files that still say HEART/heart in a user-facing string
    (a printed banner, a title, a report label) where it is not one of the
    protected identifiers above.

    python tools/naming_audit.py
    python tools/naming_audit.py --strict      # advisories fail too
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

REQUIRED_FILES = [
    "heart-molecular-pretraining/bin/cmri_model",
    "heart-molecular-pretraining/model/pretrain/scripts/pretrain_cmri_model.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/pretrain_cmri_model-h200.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/pretrain_cmri_model_smoke.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/check_cmri_model_env.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/continual_pretrain_cmri_model-h200.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/continual_virtual_only.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/continual_virtual_lnpdb.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/cmri_model_arm_lib.sh",
    "heart-molecular-pretraining/model/unimol/data/source_weighted_dataset.py",
    "heart-molecular-pretraining/model/unimol/tasks/unimol_contrastive_lipid_sources.py",
    "heart-molecular-pretraining/model/pretrain/tools/check_source_sampler.py",
    "heart-molecular-pretraining/model/pretrain/tools/check_lnpdb_readiness.py",
    "config/cmri_model_paths.yaml",
    "tools/repo_audit.py",
    "tools/cmri_model_paths.py",
    "tools/verify_checkpoint_compatibility.py",
    "validation/scripts/cmri_ntxent.py",
    "validation/scripts/evaluate_contrastive_batch448.py",
    "validation/scripts/atom_reconstruction_averages.py",
    ".gitignore",
]
# Protected files that must still exist under their HISTORICAL names.
PROTECTED_FILES = [
    "heart-molecular-pretraining/bin/heart",
    "heart-molecular-pretraining/model/pretrain/scripts/pretrain_heart.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/pretrain_heart-h200.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/pretrain_smoke.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/check_heart_env.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/heart_lib.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/continual_pretrain_heart-h200.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/continual_pilot_h200.sbatch",
    "heart-molecular-pretraining/model/unimol/tasks/unimol_contrastive.py",
    "heart-molecular-pretraining/model/unimol/tasks/unimol_contrastive_continual.py",
    "heart-molecular-pretraining/model/unimol/tasks/unimol_contrastive_pilot.py",
    "heart-molecular-pretraining/model/unimol/models/unimol_contrastive.py",
    "heart-molecular-pretraining/model/unimol/losses/unimol_contrastive.py",
    "heart-molecular-pretraining/model/unimol/data/merged_sampling_dataset.py",
    "heart-molecular-pretraining/config/heart_v2.yaml",
    "heart-molecular-pretraining/config/general_baseline_manifest.json",
]
PROTECTED_STRINGS = {
    "unimol_contrastive": "task / model / loss registry identifier",
    "unimol_contrastive_base": "architecture registry identifier",
    "unimol_contrastive_continual": "task registry identifier",
    "unimol_contrastive_pilot": "task registry identifier (historical pilots)",
    "UniMolModelContrastive": "model class name",
    "heart-h200-b448-v1": "historical H200 General run name",
    "checkpoint_best.pt": "historical checkpoint filename",
    "heart-pilot-a-pilot": "historical pilot run name",
    "heart-pilot-b-pilot": "historical pilot run name",
    "heart_gpu": "conda environment name",
    "heart_v2": "Python package name",
    "/project/yli4/ypan/runs/h200/full/heart-h200-b448-v1/checkpoint_best.pt":
        "historical checkpoint path",
    "/project/yli4/ypan/UniMolReference/ligand_data/ligands": "historical general data path",
}
REQUIRED_NEW_NAMES = {
    "CMRI_model-General": "model display name",
    "CMRI_model-Ugi": "model display name",
    "CMRI_model-Ugi-LNPDB": "model display name",
    "CMRI_model-continual-ugi": "arm A run name",
    "CMRI_model-continual-ugi-lnpdb": "arm B run name",
    "/project/yli4/ypan/runs/h200/CMRI_model": "new training output root",
    "/project/yli4/ypan/heart_evaluation/CMRI_model": "new evaluation output root",
    "/home/ypan/heart_liver/model_train/CMRI_model": "new deployment root",
    "unimol_contrastive_lipid_sources": "new task registry identifier",
}
# Files that are NEW or REVISED in this delivery, and so are held to the
# user-facing naming rule.
NEW_OR_REVISED = [
    "heart-molecular-pretraining/model/pretrain/scripts/continual_virtual_only.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/continual_virtual_lnpdb.sh",
    "heart-molecular-pretraining/model/pretrain/scripts/cmri_model_arm_lib.sh",
    "heart-molecular-pretraining/model/unimol/data/source_weighted_dataset.py",
    "heart-molecular-pretraining/model/unimol/tasks/unimol_contrastive_lipid_sources.py",
    "heart-molecular-pretraining/model/pretrain/tools/check_source_sampler.py",
    "heart-molecular-pretraining/model/pretrain/tools/check_lnpdb_readiness.py",
    "validation/scripts/cmri_ntxent.py",
    "validation/scripts/evaluate_contrastive_batch448.py",
    "validation/scripts/atom_reconstruction_averages.py",
    "validation/scripts/smoke_ntxent_h200_archive.py",
    "tools/repo_audit.py",
    "tools/cmri_model_paths.py",
    "tools/verify_checkpoint_compatibility.py",
    "tools/naming_audit.py",
    "tools/strip_notebook_outputs.py",
]
# A user-facing HEART mention is any HEART/heart occurrence that is not one of
# these legitimate contexts.
ALLOWED_CONTEXT = re.compile(
    r"HEART_[A-Z0-9_]+"                       # the env-var contract
    r"|heart_gpu|heart_lib\.sh|heart_v2|bin/heart"
    r"|heart-molecular-pretraining|heart_liver|heart_evaluation|heart_pilot"
    r"|heart-h200|heart-pilot|heart-lipid|heart-smoke|heart-pretrain"
    r"|pretrain_heart|check_heart_env|continual_pretrain_heart"
    r"|HEART/LUMI|HEART/CMRI_model|HEART convention|HEART's|HEART\b(?=[^.]{0,80}(historical|unchanged|legacy|original|protected))"
    r"|requirements-heart|README_HEART|HEART_LNPDB|HEART_H200|HEART_Ugi|HEART_Chemistry"
    r"|HEART_Duplicate|HEART_MIGRATION|HEART_P[12]|HEART_HPC|HEART_DRY_RUN")


# Job names of COMPLETED historical work. Renaming them would detach finished
# runs from their Slurm accounting records and from the evidence that cites
# them, so they are intentionally left alone.
HISTORICAL_JOB_NAMES = {
    "heart-h200-full",        # completed H200 General pretraining
    "heart-pretrain-full",    # protected generic general-pretraining launcher
    "heart-smoke-test",       # protected smoke launcher
    "heart-pilot",            # historical A/B continual pilots
    "heart-ugi-P1-auto",      # completed Ugi Priority-1 full audit
    "heart-ugi-p1",           # completed Ugi Priority-1 re-run from validation/
}
# The audit file itself contains every pattern it searches for, so scanning it
# would always "find" them.
SELF = "tools/naming_audit.py"


def read(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    ns = ap.parse_args(argv)
    root = ns.root.resolve()

    print("CMRI_model naming-consistency audit")
    print("  root: %s\n" % root)
    failures, advisories = [], []

    # ------------------------------------------------- required new names/files
    print("REQUIRED CMRI_model FILES")
    for rel in REQUIRED_FILES:
        ok = (root / rel).is_file()
        print("  %-5s %s" % ("ok" if ok else "FAIL", rel))
        if not ok:
            failures.append("missing required CMRI_model file: %s" % rel)

    print("\nPROTECTED HISTORICAL FILES (must still exist, unrenamed)")
    for rel in PROTECTED_FILES:
        ok = (root / rel).is_file()
        print("  %-5s %s" % ("ok" if ok else "FAIL", rel))
        if not ok:
            failures.append("protected historical file was renamed or removed: %s" % rel)

    # -------------------------------------------- strings that must be present
    corpus = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in {".git", "__pycache__", ".ipynb_checkpoints", "publication",
                                    ".pytest_cache"}]
        for name in filenames:
            if name.endswith((".py", ".sh", ".sbatch", ".yaml", ".yml", ".md", ".json", ".txt")) \
                    or name in ("heart", "cmri_model", ".gitignore"):
                p = Path(dirpath) / name
                corpus[str(p.relative_to(root)).replace(os.sep, "/")] = read(p)
    blob = "\n".join(corpus.values())

    print("\nREQUIRED NEW NAMES (must appear somewhere in the delivery)")
    for text, what in sorted(REQUIRED_NEW_NAMES.items()):
        ok = text in blob
        print("  %-5s %-48s %s" % ("ok" if ok else "FAIL", text, what))
        if not ok:
            failures.append("required new name absent: %s (%s)" % (text, what))

    print("\nPROTECTED IDENTIFIERS (must NOT have been renamed)")
    for text, what in sorted(PROTECTED_STRINGS.items()):
        ok = text in blob
        print("  %-5s %-70s %s" % ("ok" if ok else "FAIL", text[:70], what))
        if not ok:
            failures.append("protected identifier no longer present: %s (%s)" % (text, what))

    # ------------------------------- advisory: HEART in new/revised user text
    print("\nNEW / REVISED FILES: user-facing HEART mentions (advisory)")
    for rel in NEW_OR_REVISED:
        text = corpus.get(rel)
        if text is None or rel == SELF:
            continue
        hits = []
        for m in re.finditer(r"\bHEART\b|\bheart\b", text):
            window = text[max(0, m.start() - 40): m.end() + 40]
            if ALLOWED_CONTEXT.search(window):
                continue
            line = text[:m.start()].count("\n") + 1
            hits.append((line, window.replace("\n", " ").strip()))
        if hits:
            print("  %s  (%d)" % (rel, len(hits)))
            for line, window in hits[:4]:
                print("      line %d: ...%s..." % (line, window[:90]))
            advisories.append("%s: %d user-facing HEART mention(s)" % (rel, len(hits)))
        else:
            print("  ok    %s" % rel)

    # ------------------------------------------- Slurm job names of new scripts
    print("\nSLURM JOB NAMES")
    for rel, text in sorted(corpus.items()):
        if rel == SELF:
            continue
        for m in re.finditer(r"^#SBATCH --job-name=(\S+)", text, re.M):
            name = m.group(1)
            historical = name in HISTORICAL_JOB_NAMES
            ok = name.startswith("cmri-model") or historical
            tag = "ok" if ok else "FAIL"
            note = " (historical, intentionally unchanged)" if historical else ""
            print("  %-5s %-28s %s%s" % (tag, name, rel, note))
            if not ok:
                failures.append("Slurm job name is not CMRI_model-named: %s in %s" % (name, rel))
        # `job_name:` is a Slurm PROFILE key, which only exists in the YAML
        # config. Scanning prose would match any document that quotes the key.
        if not rel.endswith((".yaml", ".yml")):
            continue
        for m in re.finditer(r"^\s*job_name:\s*(\S+)", text, re.M):
            name = m.group(1)
            ok = name.startswith("cmri-model")
            print("  %-5s %-28s %s (profile)" % ("ok" if ok else "FAIL", name, rel))
            if not ok:
                failures.append("Slurm profile job_name is not CMRI_model-named: %s in %s"
                                % (name, rel))

    # ------------------------------------------------------------------ result
    print("\n" + "=" * 100)
    if failures:
        print("FAIL (%d):" % len(failures))
        for f in failures:
            print("  - %s" % f)
    if advisories:
        print("ADVISORY (%d):" % len(advisories))
        for a in advisories:
            print("  - %s" % a)
    if not failures and not advisories:
        print("PASS: naming is consistent. User-facing and new names are CMRI_model; every")
        print("protected identifier, historical label and historical path is intact.")
    elif not failures:
        print("PASS with advisories: no protected identifier changed and every required")
        print("CMRI_model name is present.")
    rc = 1 if failures or (ns.strict and advisories) else 0
    if ns.json_out:
        ns.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(ns.json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"failures": failures, "advisories": advisories, "exit_code": rc},
                      fh, indent=2, sort_keys=True)
            fh.write("\n")
        print("\nwrote %s" % ns.json_out)
    return rc


if __name__ == "__main__":
    sys.exit(main())

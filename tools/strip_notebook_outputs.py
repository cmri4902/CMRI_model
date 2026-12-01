#!/usr/bin/env python3
"""CMRI_model: produce cleared, output-free notebook copies for publication.

Executed notebooks in this project embed unpublished research output: base64
figure images, result tables, internal HPC paths in stream output, and in some
cases stack traces. Those outputs are historical evidence and are PRESERVED —
this tool never modifies an input notebook and never deletes anything. It
writes a separate, cleared copy whose code is identical but whose outputs are
removed, under

    publication/notebooks_source/<same relative path>

Those cleared copies are the ones `.gitignore` allows to be tracked.

WHAT IS REMOVED
    * every cell's `outputs` (emptied) and `execution_count` (set to null)
    * notebook-level `metadata.widgets` and `metadata.execution`
    * `metadata.kernelspec` is KEPT: it records that the notebook runs in
      heart_gpu, which a reader needs.

WHAT IS NOT CHANGED
    * cell source, cell order, cell types, markdown, notebook format version.
      A cleared copy is byte-comparable to the original on source alone, which
      `--verify` checks.

A cleared copy can still contain restricted information IN ITS CODE — absolute
HPC paths, data roots, run names. This tool reports every line of remaining
source that looks like an internal absolute path so a reviewer can decide,
rather than silently rewriting research code.

    python tools/strip_notebook_outputs.py                  # clear everything
    python tools/strip_notebook_outputs.py --verify          # check copies match
    python tools/strip_notebook_outputs.py --only validation/notebooks
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

INTERNAL_PATH = re.compile(
    r"(/home/ypan\S*|/project/yli4\S*|/scratch/\S*|/mnt/home/\S*|C:[\\/]XuLab\S*)")
SKIP_DIRS = {".ipynb_checkpoints", "__pycache__", ".git", "publication"}


def clear_notebook(nb):
    cleared = 0
    for cell in nb.get("cells", []):
        if cell.get("outputs"):
            cleared += len(cell["outputs"])
        if "outputs" in cell:
            cell["outputs"] = []
        if "execution_count" in cell:
            cell["execution_count"] = None
        meta = cell.get("metadata") or {}
        for key in ("execution", "collapsed", "scrolled"):
            meta.pop(key, None)
        cell["metadata"] = meta
    meta = nb.get("metadata") or {}
    for key in ("widgets", "execution"):
        meta.pop(key, None)
    nb["metadata"] = meta
    return cleared


def source_of(nb):
    return ["".join(c.get("source", [])) for c in nb.get("cells", [])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--out", default="publication/notebooks_source",
                    help="output directory relative to --root")
    ap.add_argument("--only", default=None, help="limit to notebooks under this relative path")
    ap.add_argument("--verify", action="store_true",
                    help="check existing cleared copies against their originals and exit")
    ns = ap.parse_args(argv)

    root = ns.root.resolve()
    out_root = root / ns.out
    notebooks = []
    for path in sorted(root.rglob("*.ipynb")):
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if ns.only and not str(rel).replace("\\", "/").startswith(ns.only.rstrip("/")):
            continue
        notebooks.append(rel)

    if not notebooks:
        print("no notebooks found under %s" % root)
        return 1

    print("CMRI_model notebook clearing")
    print("  root : %s" % root)
    print("  out  : %s" % out_root)
    print("  mode : %s\n" % ("VERIFY (writes nothing)" if ns.verify else "write cleared copies"))

    problems, flagged, total_cleared = [], [], 0
    for rel in notebooks:
        src = root / rel
        dst = out_root / rel
        with open(src, encoding="utf-8") as fh:
            original = json.load(fh)
        copy = json.loads(json.dumps(original))
        cleared = clear_notebook(copy)
        total_cleared += cleared
        if ns.verify:
            if not dst.is_file():
                problems.append("missing cleared copy: %s" % rel)
                continue
            with open(dst, encoding="utf-8") as fh:
                existing = json.load(fh)
            if source_of(existing) != source_of(original):
                problems.append("cleared copy source differs from the original: %s" % rel)
            if any(c.get("outputs") for c in existing.get("cells", [])):
                problems.append("cleared copy still has outputs: %s" % rel)
            print("  verified %s" % rel)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(dst, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(copy, fh, indent=1, sort_keys=True, ensure_ascii=False)
                fh.write("\n")
            size_in = src.stat().st_size
            size_out = dst.stat().st_size
            print("  %-78s %7.2f -> %5.2f MiB  (%d output(s) removed)"
                  % (str(rel).replace("\\", "/")[:78], size_in / 2 ** 20, size_out / 2 ** 20,
                     cleared))
        # remaining internal paths in CODE (not rewritten; reported for review)
        hits = set()
        for text in source_of(copy):
            hits.update(m.group(0).rstrip("'\",)") for m in INTERNAL_PATH.finditer(text))
        if hits:
            flagged.append((rel, sorted(hits)[:6], len(hits)))

    if flagged:
        print("\nREVIEW: internal absolute paths remain in notebook CODE (not rewritten):")
        for rel, examples, n in flagged:
            print("  %s  (%d distinct)" % (str(rel).replace("\\", "/"), n))
            for ex in examples:
                print("      %s" % ex)
        print("\nThese are research code, not outputs. A reviewer must confirm they are cleared")
        print("for a public repository, or replace them with configurable settings from")
        print("config/cmri_model_paths.yaml before publication.")

    if problems:
        print("\nPROBLEMS (%d):" % len(problems))
        for p in problems:
            print("  FAIL  %s" % p)
        return 1
    if ns.verify:
        print("\nPASS  every cleared copy matches its original on source and has no outputs.")
    else:
        print("\nWrote %d cleared notebook(s); %d output(s) removed in total." % (len(notebooks),
                                                                                 total_cleared))
        print("Originals are UNCHANGED. Re-run with --verify after any notebook edit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

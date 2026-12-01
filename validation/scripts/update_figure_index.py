#!/usr/bin/env python3
"""CMRI_model: rebuild validation/figures_for_slides/FIGURE_INDEX.csv.

The historical index has three columns -- `figure_name`, `copied_from`,
`stored_at` -- and lists every figure that was copied into the slide tree. The
revision adds the `pi_revision/` figures, so the index has to grow without
losing a historical row or rewriting a historical path.

Rules this tool follows
    * every existing row is KEPT verbatim, including its recorded
      `/mnt/home/...` paths, even where that path no longer resolves. The
      index is a record of where a figure came from, not a live path list.
    * new rows are APPENDED for figures found in the slide tree that the index
      does not already list.
    * a figure that the index lists but that is no longer on disk is REPORTED,
      not deleted: a removed figure is a finding, not something to tidy away.
    * `--check` reports what would change and writes nothing.

    python update_figure_index.py --figures-root <validation>/figures_for_slides
    python update_figure_index.py --check
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

FIELDS = ["figure_name", "copied_from", "stored_at"]
FIGURE_SUFFIXES = {".png", ".svg", ".pdf", ".eps", ".tif", ".tiff", ".jpg", ".jpeg"}

# Where a revised figure's source evidence lives, so `copied_from` is truthful.
REVISION_SOURCES = {
    "pi_revision": "validation/evidence/general/pi_revision",
    "chemistry_revision": "validation/evidence/chemistry/revision",
}


def read_index(path):
    if not Path(path).is_file():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures-root", type=Path, required=True)
    ap.add_argument("--index", type=Path, default=None,
                    help="defaults to FIGURE_INDEX.csv inside --figures-root")
    ap.add_argument("--deployment-root", default="/home/ypan/heart_liver/model_train/CMRI_model",
                    help="prefix recorded in new rows")
    ap.add_argument("--check", action="store_true", help="report only; write nothing")
    ns = ap.parse_args(argv)

    root = ns.figures_root.resolve()
    index_path = ns.index or (root / "FIGURE_INDEX.csv")
    existing = read_index(index_path)
    listed = {row["stored_at"] for row in existing}
    listed_names = {row["figure_name"] for row in existing}

    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if Path(name).suffix.lower() not in FIGURE_SUFFIXES:
                continue
            path = Path(dirpath) / name
            rel = path.relative_to(root).as_posix()
            found.append((name, rel, path))

    new_rows = []
    for name, rel, path in found:
        stored = "%s/validation/figures_for_slides/%s" % (ns.deployment_root.rstrip("/"), rel)
        if stored in listed or name in listed_names:
            continue
        source = None
        for marker, evidence in REVISION_SOURCES.items():
            if marker in rel:
                source = "%s/%s/%s" % (ns.deployment_root.rstrip("/"), evidence, name)
                break
        new_rows.append({"figure_name": name,
                         "copied_from": source or "(generated in place by the revision)",
                         "stored_at": stored})

    on_disk = {"%s/validation/figures_for_slides/%s" % (ns.deployment_root.rstrip("/"), rel)
               for _, rel, _ in found}
    vanished = [row for row in existing
                if row["stored_at"].startswith(ns.deployment_root.rstrip("/"))
                and row["stored_at"] not in on_disk]

    print("CMRI_model figure index")
    print("  figures root : %s" % root)
    print("  index        : %s" % index_path)
    print("  existing rows: %d" % len(existing))
    print("  figures found: %d" % len(found))
    print("  new rows     : %d" % len(new_rows))
    for row in new_rows:
        print("    + %s" % row["stored_at"])
    if vanished:
        print("  REPORTED, NOT REMOVED — listed but not on disk (%d):" % len(vanished))
        for row in vanished:
            print("    ! %s" % row["stored_at"])
        print("    A figure in the index that is gone from disk is a finding. Restore it or")
        print("    record why it was removed; this tool never deletes an index row.")

    if ns.check:
        print("\n--check: nothing written.")
        return 0
    if not new_rows:
        print("\nIndex already current; nothing written.")
        return 0

    tmp = index_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for row in existing + new_rows:
            writer.writerow({k: row.get(k, "") for k in FIELDS})
    os.replace(tmp, index_path)
    print("\nWrote %s (%d rows: %d historical kept verbatim, %d appended)"
          % (index_path, len(existing) + len(new_rows), len(existing), len(new_rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

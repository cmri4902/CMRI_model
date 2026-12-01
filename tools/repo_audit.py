#!/usr/bin/env python3
"""CMRI_model: repository size, restricted-artifact and publication-clearance audit.

Run this BEFORE anything is staged, committed or pushed, and again after any
`git add`. Intended remote: https://github.com/cmri4902/CMRI_model (subject to
institutional authorization; this tool never pushes, stages or deletes).

WHAT IT CHECKS
--------------
 1. Working-tree size: total bytes, file count, the largest files, and the
    size broken down by directory and by extension.
 2. Restricted / heavyweight artifact classes (checkpoints, LMDBs, .npy/.npz
    arrays, archives, logs, TensorBoard events, raw chemistry data, anything
    that looks like a credential), with the total each class contributes.
 3. Whether `.gitignore` actually covers each one. Uses
    `git check-ignore --no-index` when a git checkout exists, and falls back to
    its own pattern matcher otherwise, so the audit works before `git init`.
 4. TRACKED files that match a restricted pattern. **Adding a path to
    .gitignore does not untrack a file git already tracks**, and a file that
    reached any commit stays in history and in every clone. The tool prints
    the exact `git rm --cached` commands and, when the path is already in a
    commit, flags it as a PUBLICATION BLOCKER that needs history rewriting or
    a fresh repository, not a cleanup commit.
 5. The estimated size of what a clone would actually contain.

EXIT CODES
----------
 0  clean, or only advisory findings
 1  restricted or oversized artifacts are TRACKED (do not push)
 2  a restricted artifact is already in git history (publication blocker)

    python tools/repo_audit.py                 # audit the working tree
    python tools/repo_audit.py --strict        # fail on advisory findings too
    python tools/repo_audit.py --top 40 --json-out reports/repo_audit.json
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

# Classes of file that must never be tracked in this repository.
RESTRICTED = {
    "model checkpoint / weights": ["*.pt", "*.pth", "*.ckpt", "*.safetensors", "*.bin",
                                   "*.onnx", "*.h5", "*.hdf5", "*.pb"],
    "LMDB / database": ["*.lmdb", "data.mdb", "lock.mdb", "*.mdb", "*.sqlite", "*.sqlite3",
                        "*.db"],
    "generated numeric array": ["*.npy", "*.npz", "*.memmap", "*.parquet", "*.feather"],
    "archive / raw dataset": ["*.zip", "*.tar", "*.tar.gz", "*.tgz", "*.gz", "*.bz2", "*.xz",
                              "*.7z", "*.rar", "*.sdf", "*.mol2", "*.pdb", "*.cif"],
    "serialised python object": ["*.pkl", "*.pickle", "*.joblib"],
    "log / tensorboard": ["*.log", "events.out.tfevents.*", "*.tfevents", "memory-*.tsv",
                          "slurm-*.out", "slurm-*.err"],
    "credential-shaped": ["*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*",
                          ".netrc", "credentials*", "*secret*", "*token*"],
}
# Directory prefixes that hold unpublished research output or restricted data.
RESTRICTED_DIRS = [
    "validation/evidence/", "validation/figures_for_slides/", "validation/logs/",
    "summary_figures/", "runs/", "reports/local_test_run/",
    "model/pretrain/lipid_library/inputs/", "HEART_LNPDB_Adapter/prepared/",
]
SKIP_WALK = {".git", "__pycache__", ".ipynb_checkpoints", ".pytest_cache", ".venv", "venv",
             "node_modules", ".mypy_cache", ".ruff_cache"}

# Advisory size limits for a source-focused repository.
MAX_TRACKED_TOTAL_MB = 50.0
MAX_SINGLE_TRACKED_MB = 5.0


def human(n):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return "%.1f %s" % (n, unit) if unit != "B" else "%d B" % n
        n /= 1024.0


def run_git(root, *args):
    try:
        out = subprocess.run(["git", "-C", str(root)] + list(args), capture_output=True,
                             text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    return out if out.returncode == 0 else None


def is_git_repo(root):
    return run_git(root, "rev-parse", "--git-dir") is not None


def classify(rel, name):
    """(class, pattern) of a restricted file, or (None, None)."""
    lower = name.lower()
    posix = rel.replace(os.sep, "/")
    for prefix in RESTRICTED_DIRS:
        if posix.startswith(prefix) or ("/" + prefix) in ("/" + posix):
            return "unpublished research output", prefix
    for label, patterns in RESTRICTED.items():
        for pat in patterns:
            if fnmatch.fnmatch(lower, pat) or fnmatch.fnmatch(posix.lower(), "*/" + pat):
                return label, pat
    return None, None


def load_gitignore(root):
    path = Path(root) / ".gitignore"
    if not path.is_file():
        return []
    rules = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rules.append(line)
    return rules


def ignored_by_rules(rel, rules):
    """Fallback matcher for use before `git init` (conservative, not exhaustive)."""
    posix = rel.replace(os.sep, "/")
    parts = posix.split("/")
    hit = False
    for rule in rules:
        negate = rule.startswith("!")
        pat = rule[1:] if negate else rule
        pat = pat.rstrip("/")
        if not pat:
            continue
        matched = (fnmatch.fnmatch(posix, pat) or fnmatch.fnmatch(posix, pat + "/*")
                   or fnmatch.fnmatch(posix, "*/" + pat)
                   or fnmatch.fnmatch(posix, "*/" + pat + "/*")
                   or any(fnmatch.fnmatch(p, pat) for p in parts))
        if matched:
            hit = not negate
    return hit


def walk(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_WALK]
        for name in filenames:
            full = os.path.join(dirpath, name)
            try:
                size = os.path.getsize(full)
            except OSError:
                continue
            yield os.path.relpath(full, root), name, size


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--top", type=int, default=25, help="largest files to list")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero on advisory findings as well")
    ap.add_argument("--json-out", type=Path, default=None)
    ns = ap.parse_args(argv)

    root = ns.root.resolve()
    print("CMRI_model repository audit")
    print("  root   : %s" % root)
    print("  remote : https://github.com/cmri4902/CMRI_model  (authorization required; this tool")
    print("           never stages, commits, pushes or deletes anything)")

    files = list(walk(root))
    total = sum(s for _, _, s in files)
    git = is_git_repo(root)
    rules = load_gitignore(root)
    print("  git    : %s   .gitignore rules: %d\n"
          % ("checkout present" if git else "NOT a git checkout yet", len(rules)))

    tracked = set()
    committed = set()
    if git:
        out = run_git(root, "ls-files", "-z")
        if out:
            tracked = {p for p in out.stdout.split("\0") if p}
        out = run_git(root, "log", "--pretty=format:", "--name-only", "--all")
        if out:
            committed = {p.strip() for p in out.stdout.splitlines() if p.strip()}

    # ---------------------------------------------------------------- ignore status
    def is_ignored(rel):
        if git:
            r = subprocess.run(["git", "-C", str(root), "check-ignore", "--no-index", "-q", rel],
                               capture_output=True)
            return r.returncode == 0
        return ignored_by_rules(rel, rules)

    by_class = defaultdict(lambda: {"n": 0, "bytes": 0, "ignored": 0, "tracked": [],
                                    "examples": []})
    by_dir = defaultdict(int)
    by_ext = defaultdict(lambda: {"n": 0, "bytes": 0})
    unignored_restricted = []
    tracked_restricted = []
    history_restricted = []

    for rel, name, size in files:
        posix = rel.replace(os.sep, "/")
        by_dir[posix.split("/")[0] if "/" in posix else "(root)"] += size
        ext = os.path.splitext(name)[1].lower() or "(none)"
        by_ext[ext]["n"] += 1
        by_ext[ext]["bytes"] += size
        label, pat = classify(rel, name)
        if label is None:
            continue
        entry = by_class[label]
        entry["n"] += 1
        entry["bytes"] += size
        if len(entry["examples"]) < 3:
            entry["examples"].append("%s (%s)" % (posix, human(size)))
        if is_ignored(rel):
            entry["ignored"] += 1
        else:
            unignored_restricted.append((posix, label, pat, size))
        if posix in tracked:
            entry["tracked"].append(posix)
            tracked_restricted.append((posix, label, size))
        if posix in committed:
            history_restricted.append((posix, label, size))

    # ---------------------------------------------------------------- report
    print("WORKING TREE")
    print("  %d files, %s total" % (len(files), human(total)))
    print("\n  size by top-level directory:")
    for d, size in sorted(by_dir.items(), key=lambda kv: -kv[1]):
        print("    %-34s %10s" % (d, human(size)))
    print("\n  size by extension (top 12):")
    for ext, v in sorted(by_ext.items(), key=lambda kv: -kv[1]["bytes"])[:12]:
        print("    %-12s %6d file(s) %10s" % (ext, v["n"], human(v["bytes"])))

    print("\n  largest %d files:" % ns.top)
    for rel, name, size in sorted(files, key=lambda f: -f[2])[:ns.top]:
        posix = rel.replace(os.sep, "/")
        flags = []
        if is_ignored(rel):
            flags.append("ignored")
        if posix in tracked:
            flags.append("TRACKED")
        label, _ = classify(rel, name)
        if label:
            flags.append(label)
        print("    %10s  %-70s %s" % (human(size), posix[:70], ", ".join(flags) or "-"))

    print("\nRESTRICTED / HEAVYWEIGHT CLASSES")
    print("  %-30s %5s %12s %9s %8s" % ("class", "files", "bytes", "ignored", "TRACKED"))
    for label, v in sorted(by_class.items(), key=lambda kv: -kv[1]["bytes"]):
        print("  %-30s %5d %12s %9d %8d"
              % (label, v["n"], human(v["bytes"]), v["ignored"], len(v["tracked"])))
        for ex in v["examples"]:
            print("      e.g. %s" % ex)

    rc = 0
    advisory = []

    if unignored_restricted:
        print("\nNOT COVERED BY .gitignore (%d):" % len(unignored_restricted))
        for posix, label, pat, size in sorted(unignored_restricted, key=lambda r: -r[3])[:40]:
            print("  %10s  %-60s  %s" % (human(size), posix[:60], label))
        advisory.append("%d restricted file(s) are not matched by .gitignore"
                        % len(unignored_restricted))
    else:
        print("\n  every restricted file in the working tree is covered by .gitignore.")

    if tracked_restricted:
        rc = 1
        print("\n*** TRACKED RESTRICTED FILES (%d) — DO NOT PUSH ***" % len(tracked_restricted))
        print("Adding a path to .gitignore does NOT untrack it. Untrack each one:")
        for posix, label, size in sorted(tracked_restricted, key=lambda r: -r[2]):
            print("  git rm --cached -- %s        # %s, %s" % (posix, label, human(size)))
        print("Then commit the removal and re-run this audit.")

    if history_restricted:
        rc = 2
        print("\n*** PUBLICATION BLOCKER: ALREADY IN GIT HISTORY (%d) ***"
              % len(history_restricted))
        print("These paths exist in at least one commit, so they ship with EVERY clone even")
        print("after `git rm --cached`. `git rm` does not remove them from history.")
        for posix, label, size in sorted(history_restricted, key=lambda r: -r[2]):
            print("  %-60s %s, %s" % (posix[:60], label, human(size)))
        print("Resolution requires rewriting history (git filter-repo) or recreating the")
        print("repository from a clean tree. Escalate; do not push and do not 'fix' with a")
        print("follow-up commit.")

    if git and tracked:
        tracked_bytes = 0
        oversize = []
        for rel, name, size in files:
            posix = rel.replace(os.sep, "/")
            if posix in tracked:
                tracked_bytes += size
                if size > MAX_SINGLE_TRACKED_MB * 1024 * 1024:
                    oversize.append((posix, size))
        print("\nCLONE ESTIMATE")
        print("  tracked files : %d" % len(tracked))
        print("  tracked bytes : %s (advisory limit %.0f MiB)"
              % (human(tracked_bytes), MAX_TRACKED_TOTAL_MB))
        if tracked_bytes > MAX_TRACKED_TOTAL_MB * 1024 * 1024:
            advisory.append("tracked content is %s, above the %.0f MiB advisory limit for a "
                            "source-focused repository"
                            % (human(tracked_bytes), MAX_TRACKED_TOTAL_MB))
        for posix, size in sorted(oversize, key=lambda r: -r[1]):
            advisory.append("tracked file over %.0f MiB: %s (%s)"
                            % (MAX_SINGLE_TRACKED_MB, posix, human(size)))
    else:
        print("\nCLONE ESTIMATE")
        print("  no git checkout yet. After `git init && git add -A` re-run this audit: that is")
        print("  the only point at which the TRACKED set, and therefore the clone size, exists.")
        source_bytes = sum(s for rel, name, s in files
                           if not is_ignored(rel))
        print("  bytes NOT matched by .gitignore (what `git add -A` would stage): %s"
              % human(source_bytes))
        if source_bytes > MAX_TRACKED_TOTAL_MB * 1024 * 1024:
            advisory.append("`git add -A` would stage %s, above the %.0f MiB advisory limit"
                            % (human(source_bytes), MAX_TRACKED_TOTAL_MB))

    if advisory:
        print("\nADVISORY (%d):" % len(advisory))
        for a in advisory:
            print("  - %s" % a)
        if ns.strict and rc == 0:
            rc = 1

    print("\nRESULT: %s" % {0: "no tracked restricted artifacts found",
                            1: "TRACKED restricted or oversized artifacts — DO NOT PUSH",
                            2: "RESTRICTED ARTIFACT IN HISTORY — publication blocker"}[rc])
    print("Nothing was staged, committed, pushed or deleted. Original research results are")
    print("untouched: they stay in the working directory and on the HPC Project filesystem.")

    if ns.json_out:
        payload = {
            "root": str(root), "n_files": len(files), "total_bytes": total,
            "git_checkout": bool(git), "n_tracked": len(tracked),
            "largest": [{"path": r.replace(os.sep, "/"), "bytes": s}
                        for r, _, s in sorted(files, key=lambda f: -f[2])[:ns.top]],
            "by_class": {k: {kk: vv for kk, vv in v.items() if kk != "examples"}
                         for k, v in by_class.items()},
            "by_top_level_dir": {k: v for k, v in sorted(by_dir.items(), key=lambda kv: -kv[1])},
            "unignored_restricted": [{"path": p, "class": c, "bytes": s}
                                     for p, c, _, s in unignored_restricted],
            "tracked_restricted": [{"path": p, "class": c, "bytes": s}
                                   for p, c, s in tracked_restricted],
            "history_restricted": [{"path": p, "class": c, "bytes": s}
                                   for p, c, s in history_restricted],
            "advisory": advisory, "exit_code": rc,
        }
        ns.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(ns.json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print("\nwrote %s" % ns.json_out)
    return rc


if __name__ == "__main__":
    sys.exit(main())

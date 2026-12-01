#!/usr/bin/env python3
"""Explain WHY a protected file fails the General baseline integrity check.

The integrity test reports only "this file no longer matches". That is the
right thing for a gate to do, and the wrong thing for a human deciding what
to do about it. This tool answers the next question -- what actually changed
and does it matter -- WITHOUT weakening the gate:

  * it never writes to the manifest,
  * it never rewrites, reformats or "fixes" a protected file,
  * it is read-only end to end.

It compares each mismatching protected file against the upstream bytes
recorded in the manifest, fetching the upstream blob by its recorded SHA-1
when a git object source is available, and classifies the difference:

    metadata-only      notebook kernelspec / language_info written by Jupyter
    key-order-only     JSON re-serialised by a different nbformat version
    outputs-only       execution outputs and counts added by running cells
    path-migration     only HPC deployment paths changed
    source-change      real code change -- the one that needs review

Usage
-----
    python tools/explain_baseline_mismatch.py
    python tools/explain_baseline_mismatch.py --upstream-dir /path/to/clone
    python tools/explain_baseline_mismatch.py --json-out reports/integrity.json

With --upstream-dir pointing at a git clone of the upstream repository (on the
HPC: the checkout that commit 73a5f9d lives in), the upstream blobs are read
locally with `git cat-file` and no network is used. Otherwise the tool tries
`gh api` against the manifest's upstream_repo, and if that is unavailable it
still reports the hashes and the local structure, saying plainly which parts
of the explanation it could not establish.

Exit status: 0 every difference is explained and benign, 1 a source change or
an unexplained difference was found, 2 the tool could not run.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_REPO_DIR = os.path.join(ROOT, "heart-molecular-pretraining")

# A path difference we accept as a deployment migration rather than a code
# change: home-code / project-data / Slurm-log relocation on CMRI.
PATH_PATTERNS = [
    re.compile(r"^/home/ypan/heart_liver/model_train(/|$)"),
    re.compile(r"^/project/yli4/ypan(/|$)"),
    re.compile(r"^/mnt/software(/|$)"),
]


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def serialise_notebook(nb) -> bytes:
    """nbformat's on-disk form: indent=1, non-ASCII kept, trailing newline."""
    return (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def _run(cmd, cwd=None):
    try:
        p = subprocess.run(cmd, capture_output=True, cwd=cwd, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout if p.returncode == 0 else None


class UpstreamSource:
    """Fetch an upstream blob by SHA-1, from a local clone or from GitHub."""

    def __init__(self, upstream_dir=None, repo_url=None):
        self.upstream_dir = upstream_dir
        self.repo = None
        self.how = "unavailable"
        if upstream_dir and os.path.isdir(os.path.join(upstream_dir, ".git")):
            self.how = "local git clone (%s)" % upstream_dir
        elif repo_url:
            m = re.search(r"github\.com[:/]+([^/]+)/([^/.]+)", repo_url)
            if m:
                self.repo = "%s/%s" % (m.group(1), m.group(2))
                self.how = "gh api %s" % self.repo

    def get(self, sha1):
        if self.upstream_dir and os.path.isdir(os.path.join(self.upstream_dir, ".git")):
            out = _run(["git", "cat-file", "blob", sha1], cwd=self.upstream_dir)
            if out is not None and git_blob_sha1(out) == sha1:
                return out
        if self.repo:
            out = _run(["gh", "api", "-H", "Accept: application/vnd.github.raw",
                        "repos/%s/git/blobs/%s" % (self.repo, sha1)])
            if out is not None and git_blob_sha1(out) == sha1:
                return out
        return None


def classify_notebook(up_bytes: bytes, cur_bytes: bytes) -> dict:
    """Decompose a notebook difference into independent, named causes."""
    up = json.loads(up_bytes.decode("utf-8"))
    cur = json.loads(cur_bytes.decode("utf-8"))
    causes, notes = [], []

    if len(up["cells"]) != len(cur["cells"]):
        return {"causes": ["source-change"],
                "notes": ["cell count differs: upstream %d, current %d"
                          % (len(up["cells"]), len(cur["cells"]))],
                "benign": False}

    # 1. top-level metadata (kernelspec / language_info are Jupyter-written)
    if up.get("metadata") != cur.get("metadata"):
        causes.append("metadata-only")
        for key in sorted(set(up.get("metadata", {})) | set(cur.get("metadata", {}))):
            a, b = up.get("metadata", {}).get(key), cur.get("metadata", {}).get(key)
            if a != b:
                notes.append("metadata.%s: %s -> %s"
                             % (key, json.dumps(a)[:90], json.dumps(b)[:90]))

    # 2. execution outputs / counts
    out_cells = [i for i, (a, b) in enumerate(zip(up["cells"], cur["cells"]))
                 if a.get("outputs") != b.get("outputs")
                 or a.get("execution_count") != b.get("execution_count")]
    if out_cells:
        causes.append("outputs-only")
        notes.append("execution outputs/counts differ in cells %s" % out_cells)
        for i in out_cells:
            for o in cur["cells"][i].get("outputs", []):
                if o.get("output_type") == "error":
                    notes.append("  cell[%d] recorded %s: %s"
                                 % (i, o.get("ename"), (o.get("evalue") or "")[:160]))

    # 3. cell source
    src_cells = [i for i, (a, b) in enumerate(zip(up["cells"], cur["cells"]))
                 if "".join(a.get("source", [])) != "".join(b.get("source", []))]
    for i in src_cells:
        a = "".join(up["cells"][i].get("source", []))
        b = "".join(cur["cells"][i].get("source", []))
        if _only_paths_changed(a, b):
            if "path-migration" not in causes:
                causes.append("path-migration")
            notes.append("cell[%d]: HPC deployment paths only" % i)
        else:
            causes.append("source-change")
            notes.append("cell[%d]: CODE CHANGE (not just paths)" % i)

    # 4. anything left: JSON key ordering from a different nbformat version
    probe = copy.deepcopy(up)
    probe["metadata"] = cur.get("metadata")
    for i, cell in enumerate(probe["cells"]):
        cur_cell = cur["cells"][i]
        if "outputs" in cell or "outputs" in cur_cell:
            cell["outputs"] = cur_cell.get("outputs", [])
            cell["execution_count"] = cur_cell.get("execution_count")
        cell["source"] = cur_cell.get("source")
    if serialise_notebook(probe) != cur_bytes:
        up_order = [tuple(c) for c in up["cells"]]
        cur_order = [tuple(c) for c in cur["cells"]]
        differing = [i for i, (a, b) in enumerate(zip(up_order, cur_order)) if a != b]
        if differing:
            causes.append("key-order-only")
            i = differing[0]
            notes.append("per-cell JSON key order differs in %d/%d cells "
                         "(cell[%d]: upstream %s vs current %s)"
                         % (len(differing), len(up_order), i,
                            list(up_order[i]), list(cur_order[i])))
        else:
            causes.append("unexplained")
            notes.append("a byte difference remains after accounting for the above")

    return {"causes": causes or ["identical-content"], "notes": notes,
            "benign": "source-change" not in causes and "unexplained" not in causes}


def _only_paths_changed(a: str, b: str) -> bool:
    """True if a and b differ only in absolute POSIX paths."""
    token = re.compile(r"/[A-Za-z0-9_./-]+")

    def skeleton(text):
        return token.sub("\0PATH\0", text)

    if skeleton(a) != skeleton(b):
        return False
    pa, pb = token.findall(a), token.findall(b)
    if len(pa) != len(pb):
        return False
    for x, y in zip(pa, pb):
        if x == y:
            continue
        if not any(p.match(x) for p in PATH_PATTERNS):
            return False
        if not any(p.match(y) for p in PATH_PATTERNS):
            return False
    return True


def classify_text(up_bytes: bytes, cur_bytes: bytes) -> dict:
    if up_bytes.replace(b"\r\n", b"\n") == cur_bytes.replace(b"\r\n", b"\n"):
        return {"causes": ["eol-only"], "notes": ["line endings differ only"], "benign": True}
    try:
        a = up_bytes.decode("utf-8")
        b = cur_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return {"causes": ["source-change"], "notes": ["binary difference"], "benign": False}
    if _only_paths_changed(a, b):
        return {"causes": ["path-migration"], "notes": ["HPC deployment paths only"],
                "benign": True}
    import difflib
    diff = list(difflib.unified_diff(a.splitlines(), b.splitlines(),
                                     "upstream", "current", lineterm="", n=0))
    return {"causes": ["source-change"], "notes": diff[:40], "benign": False}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-dir", default=DEFAULT_REPO_DIR,
                    help="the heart-molecular-pretraining checkout to inspect")
    ap.add_argument("--upstream-dir", default=os.environ.get("CMRI_UPSTREAM_DIR"),
                    help="a git clone containing the pinned upstream commit")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    repo = os.path.abspath(args.repo_dir)
    sys.path.insert(0, os.path.join(repo, "model", "pretrain"))
    try:
        from heart_v2 import baseline           # noqa: WPS433
    except Exception as exc:                    # pragma: no cover
        print("ERROR: cannot import heart_v2.baseline from %s: %s" % (repo, exc),
              file=sys.stderr)
        return 2

    manifest = json.load(open(baseline.MANIFEST, encoding="utf-8"))
    result = baseline.verify()
    mismatching = list(result.get("modified", []))

    print("=" * 78)
    print(" General baseline integrity -- why each protected file differs")
    print("=" * 78)
    print(" upstream repo : %s" % manifest.get("upstream_repo"))
    print(" upstream sha  : %s" % manifest.get("upstream_sha"))
    print(" protected     : %d" % result.get("n_protected", 0))
    print(" byte-identical: %d" % result.get("n_upstream_byte_identical", 0))
    print(" path-migrated : %d (hash-pinned approvals)" % len(result.get("path_migrated", [])))
    print(" MISMATCHING   : %d" % len(mismatching))
    print()

    if not mismatching:
        print("Every protected file matches upstream or an approved hash-pinned state.")
        return 0

    src = UpstreamSource(args.upstream_dir, manifest.get("upstream_repo"))
    print(" upstream blob source: %s" % src.how)
    print()

    findings, worst_ok = [], True
    for rel in mismatching:
        path = os.path.join(repo, rel)
        cur = open(path, "rb").read()
        expected = manifest["protected"][rel]
        approved = manifest.get("approved_path_migrations", {}).get(rel, {})
        entry = {
            "path": rel,
            "expected_upstream_git_blob_sha1": expected,
            "actual_git_blob_sha1": git_blob_sha1(cur),
            "approved_migration_git_blob_sha1": approved.get("new_git_blob_sha1"),
            "approved_migration_reason": approved.get("reason"),
            "size_bytes": len(cur),
        }
        print("-" * 78)
        print(rel)
        print("  expected (upstream %s) : %s" % (manifest["upstream_sha"][:7], expected))
        if approved:
            print("  approved migration       : %s" % approved.get("new_git_blob_sha1"))
            print("    reason                 : %s" % approved.get("reason"))
        print("  actual                   : %s" % entry["actual_git_blob_sha1"])

        up = src.get(expected)
        if up is None:
            entry["classification"] = {"causes": ["upstream-unavailable"], "benign": None,
                                       "notes": ["could not fetch the upstream blob; "
                                                 "re-run with --upstream-dir"]}
            print("  CAUSE                    : UNDETERMINED -- upstream blob not reachable.")
            print("                             Re-run on the HPC with --upstream-dir "
                  "pointing at a clone that has commit %s." % manifest["upstream_sha"][:7])
            worst_ok = False
        else:
            if rel.endswith(".ipynb"):
                cls = classify_notebook(up, cur)
            else:
                cls = classify_text(up, cur)
            entry["classification"] = cls
            print("  CAUSE                    : %s" % ", ".join(cls["causes"]))
            for n in cls["notes"]:
                print("      %s" % n)
            print("  VERDICT                  : %s" % ("benign (no code change)"
                                                       if cls["benign"] else
                                                       "NEEDS REVIEW -- code changed"))
            worst_ok = worst_ok and bool(cls["benign"])
        findings.append(entry)
        print()

    print("=" * 78)
    if worst_ok:
        print("All %d mismatches are explained and involve NO code change." % len(findings))
        print("Safe resolution: CMRI reviews this evidence and, if satisfied, adds one")
        print("hash-pinned entry per file to 'approved_path_migrations' in")
        print("config/general_baseline_manifest.json, recording the reason. That keeps the")
        print("gate exact -- any FURTHER change still fails. Do not regenerate the manifest.")
    else:
        print("At least one mismatch is a code change or could not be explained.")
        print("Do NOT approve these hashes. Investigate the file first.")
    print("=" * 78)

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({"upstream_sha": manifest.get("upstream_sha"),
                       "upstream_source": src.how,
                       "n_protected": result.get("n_protected"),
                       "findings": findings,
                       "all_benign": worst_ok}, fh, indent=2)
        print("wrote %s" % args.json_out)

    return 0 if worst_ok else 1


if __name__ == "__main__":
    sys.exit(main())

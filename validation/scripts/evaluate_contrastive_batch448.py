#!/usr/bin/env python3
"""CMRI_model Task 3 — frozen regrouped contrastive evaluation at group size 448.

WHAT THIS IS
------------
The historical 10K frozen evaluations ran inference at ``BATCH_MOLECULES = 8``
and recorded, per batch of 8, the UNWEIGHTED NT-Xent of that 8-molecule group
(column ``contrastive_loss`` of ``objective_batches.csv``). NT-Xent grows with
the number of negatives, so a batch-8 value (14 negatives per anchor) is not
comparable with the historical batch-448 training regime (894 negatives per
anchor) and must never be compared against the 0.624 total weighted
validation loss either.

Because the evaluator also stored the projected, L2-normalised view
embeddings for all 10,000 records (``projected_view0.npy`` /
``projected_view1.npy``, manifest row order), the contrastive objective can be
recomputed on CPU at the training group size without any new inference. This
script does that.

Label every number it produces as a **FROZEN REGROUPED EVALUATION** of one
fixed checkpoint on a fixed held-out manifest. It is NOT the historical
training trajectory, NOT the exact training batch composition (training
batches were epoch-shuffled, these groups are consecutive manifest order), and
NOT a re-measurement of the 0.624 total loss.

WHAT IT DOES, IN ORDER
----------------------
1. Inventories and verifies one or more evaluation folders: required files
   present, ``evaluation_summary.json`` status complete, recorded checkpoint /
   manifest sha256, array shapes against the recorded embedding dimension,
   finiteness, row norms, batch-table row/pair alignment, identity duplicates.
2. Reproduces the recorded batch-8 ``contrastive_loss`` per batch from the
   stored arrays and reports max/mean absolute deviation. If that
   reproduction fails the tolerance, the group-448 numbers are still written
   but flagged ``batch8_reproduced: false`` -- a failed reproduction means the
   arrays and the recorded losses do not describe the same forward pass, so
   the new result cannot be trusted.
3. Computes NT-Xent for consecutive groups of ``--group-size`` (default 448)
   in original manifest order: 22 full groups at n=10,000, plus the final
   144-record remainder reported SEPARATELY (never averaged in).
4. Computes cross-view top-1/top-5 retrieval per group (448 candidates,
   exactly one positive) separately from NT-Xent (896 views, 894 negatives).
5. Optional ``--regroup-seeds``: the same analysis over seeded permutations of
   the manifest, written to its own table and labelled a sensitivity analysis.
6. Optional ``--identity-aware``: separately labelled diagnostic that drops
   same-identity false negatives.

It never writes into the input folders.

USAGE (CPU, no GPU, no inference)
---------------------------------
    python evaluate_contrastive_batch448.py \
        --eval-dir validation=/project/yli4/ypan/heart_evaluation/general_audit_10k_v2/checkpoint_evaluation/full_10k_batch8 \
        --eval-dir train=/project/yli4/ypan/heart_evaluation/general_audit_10k_v2/checkpoint_evaluation/train_10k_batch8 \
        --out /project/yli4/ypan/heart_evaluation/CMRI_model/general/contrastive_batch448 \
        --group-size 448 --model-label CMRI_model-General

Add ``--inventory-only`` to run step 1 alone (fast provenance check).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmri_ntxent import (  # noqa: E402
    TEMPERATURE,
    cross_view_retrieval,
    group_indices,
    identity_aware_ntxent,
    l2_normalise,
    ntxent_group,
)

REQUIRED_FILES = (
    "evaluation_summary.json",
    "objective_batches.csv",
    "molecule_diagnostics.csv",
    "atom_token_class_accuracy.csv",
    "cls_view0.npy",
    "cls_view1.npy",
    "projected_view0.npy",
    "projected_view1.npy",
)
ARRAY_FILES = ("cls_view0.npy", "cls_view1.npy", "projected_view0.npy", "projected_view1.npy")

SCHEMA_VERSION = "cmri_model.contrastive_batch448/1"


# --------------------------------------------------------------------------- utils
def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path, chunk=4 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def to_float(value):
    if value is None or value == "":
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
    os.replace(tmp, path)


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})
    os.replace(tmp, path)


# ------------------------------------------------------------------------ step 1
def recovery_command(eval_dir, summary):
    """Minimal inference-only recovery command for missing/incomplete arrays.

    Writes to a NEW folder, reuses the exact recorded checkpoint, manifest and
    evaluation seed, and keeps the historical inference batch size of 8 so the
    recorded batch-8 table can still be reproduced. NOT submitted by this
    script.
    """
    checkpoint = (summary or {}).get("checkpoint", "<checkpoint from evaluation_summary.json>")
    manifest = (summary or {}).get("manifest", "<manifest sample_metadata.csv>")
    manifest_dir = str(Path(manifest).parent) if manifest and manifest.startswith("/") else "<manifest dir>"
    source = (summary or {}).get("source_lmdb", "<split>.lmdb")
    data_dir = str(Path(source).parent) if source and source.startswith("/") else "<data dir>"
    n = (summary or {}).get("n_molecules", 10000)
    return {
        "note": "Inference-only recovery. Review, then run inside an allocated GPU job. "
                "Nothing is submitted automatically. Writes to a NEW directory; the "
                "historical batch-8 outputs are never overwritten.",
        "requires": "heart_gpu environment, the revised CMRI_model source checkout, 1 GPU",
        "command": [
            "# cwd: <CMRI_model>/validation/notebooks/general",
            "#   run cell 17 of HEART_H200_One_Notebook_Project_Results.ipynb, which defines",
            "#   heart_eval_main(), then:",
            "heart_eval_main(Namespace(",
            "    repo=Path('/home/ypan/heart_liver/model_train/CMRI_model/heart-molecular-pretraining'),",
            "    unicore_dir=Path('/home/ypan/heart_liver/model_train/third_party/Uni-Core'),",
            "    data_dir=Path(%r)," % data_dir,
            "    manifest_dir=Path(%r)," % manifest_dir,
            "    checkpoint=Path(%r)," % checkpoint,
            "    out=Path('/project/yli4/ypan/heart_evaluation/CMRI_model/general/recovered_%s'),"
            % Path(eval_dir).name,
            "    limit=%s, batch_size=8, seed=13," % n,
            "    variant='trained', cpu=False, skip_embeddings=False, split='valid'))",
        ],
        "then": "re-run evaluate_contrastive_batch448.py against the recovered directory",
    }


def inventory(eval_dir, label, *, expect_records=None, expect_groups=None, strict_hashes=True):
    """Verify one evaluation folder. Returns (report, loaded) where ``loaded``
    is None when the folder cannot be used."""
    eval_dir = Path(eval_dir)
    rep = {
        "label": label,
        "eval_dir": str(eval_dir),
        "checked_utc": utc_now(),
        "problems": [],
        "warnings": [],
        "files": {},
        "usable": False,
    }
    if not eval_dir.is_dir():
        rep["problems"].append("directory does not exist")
        rep["recovery"] = recovery_command(eval_dir, None)
        return rep, None

    for name in REQUIRED_FILES:
        path = eval_dir / name
        if path.is_file():
            rep["files"][name] = {"bytes": path.stat().st_size,
                                  "mtime_utc": datetime.fromtimestamp(
                                      path.stat().st_mtime, timezone.utc).isoformat()}
        else:
            rep["files"][name] = None
            rep["problems"].append("missing required file: %s" % name)

    summary = None
    if (eval_dir / "evaluation_summary.json").is_file():
        try:
            summary = read_json(eval_dir / "evaluation_summary.json")
        except ValueError as exc:
            rep["problems"].append("evaluation_summary.json is not valid JSON: %s" % exc)

    if summary is None:
        rep["recovery"] = recovery_command(eval_dir, summary)
        return rep, None

    rep["recorded"] = {
        "status": summary.get("status"),
        "n_molecules": summary.get("n_molecules"),
        "batch_size_molecules": summary.get("batch_size_molecules"),
        "batches": summary.get("batches"),
        "checkpoint": summary.get("checkpoint"),
        "checkpoint_sha256": summary.get("checkpoint_sha256"),
        "manifest": summary.get("manifest"),
        "manifest_sha256": summary.get("manifest_sha256"),
        "source_lmdb": summary.get("source_lmdb"),
        "variant": summary.get("variant"),
        "utc": summary.get("utc"),
        "checkpoint_args": summary.get("checkpoint_args"),
        "masked_atom_accuracy": summary.get("masked_atom_accuracy"),
        "criterion_mean_over_batches": summary.get("criterion_mean_over_batches"),
    }
    if summary.get("status") != "complete":
        rep["problems"].append("evaluation_summary.json status is %r, not 'complete'"
                               % summary.get("status"))

    # --- re-verify the recorded checkpoint / manifest hashes where reachable
    for key, hkey in (("checkpoint", "checkpoint_sha256"), ("manifest", "manifest_sha256")):
        target, recorded = summary.get(key), summary.get(hkey)
        if not target or not recorded:
            rep["warnings"].append("evaluation_summary.json has no %s/%s to re-verify" % (key, hkey))
            continue
        if not Path(target).is_file():
            rep["warnings"].append("%s not reachable from this host (%s): recorded %s not re-verified"
                                   % (key, target, hkey))
            continue
        actual = sha256_file(target)
        rep.setdefault("rehashed", {})[key] = {"path": target, "recorded": recorded, "actual": actual,
                                               "match": actual == recorded}
        if actual != recorded:
            (rep["problems"] if strict_hashes else rep["warnings"]).append(
                "%s sha256 changed since the evaluation: recorded %s, now %s"
                % (key, recorded, actual))

    # --- arrays
    dim_recorded = None
    args = summary.get("checkpoint_args") or {}
    if isinstance(args, dict):
        dim_recorded = args.get("encoder_embed_dim")
    arrays = {}
    n_rows = set()
    for name in ARRAY_FILES:
        path = eval_dir / name
        if not path.is_file():
            continue
        try:
            arr = np.load(path, mmap_mode="r")
        except Exception as exc:                        # corrupted .npy
            rep["problems"].append("%s cannot be read as .npy: %s: %s"
                                   % (name, type(exc).__name__, exc))
            continue
        if arr.ndim != 2:
            rep["problems"].append("%s has shape %r; expected 2-D (n, d)" % (name, arr.shape))
            continue
        arrays[name] = arr
        n_rows.add(int(arr.shape[0]))
        rep["files"][name].update({"shape": list(arr.shape), "dtype": str(arr.dtype)})
        if dim_recorded is not None and int(arr.shape[1]) != int(dim_recorded):
            rep["problems"].append("%s has embedding dim %d; checkpoint_args records %s"
                                   % (name, arr.shape[1], dim_recorded))

    if len(n_rows) > 1:
        rep["problems"].append("array row counts disagree: %s" % sorted(n_rows))
    n = n_rows.pop() if len(n_rows) == 1 else None
    rep["n_rows_in_arrays"] = n
    if n is not None and summary.get("n_molecules") not in (None, n):
        rep["problems"].append("arrays have %d rows but evaluation_summary.json records n_molecules=%s"
                               % (n, summary.get("n_molecules")))
    if expect_records is not None and n is not None and n != expect_records:
        rep["problems"].append("expected %d records, found %d" % (expect_records, n))

    # --- batch table
    batches = []
    if (eval_dir / "objective_batches.csv").is_file():
        rows = read_csv_rows(eval_dir / "objective_batches.csv")
        batches = [{"start": int(r["start"]), "n_molecules": int(r["n_molecules"]),
                    "n_views": int(r["n_views"]),
                    "contrastive_loss": to_float(r.get("contrastive_loss")),
                    "positive_projection_cosine": to_float(r.get("positive_projection_cosine")),
                    "negative_projection_cosine": to_float(r.get("negative_projection_cosine")),
                    "contrastive_top1_view0_to_view1": to_float(r.get("contrastive_top1_view0_to_view1")),
                    "contrastive_top1_view1_to_view0": to_float(r.get("contrastive_top1_view1_to_view0"))}
                   for r in rows]
        rep["n_recorded_batches"] = len(batches)
        if expect_groups is not None and len(batches) != expect_groups:
            rep["warnings"].append("expected %d recorded batches, found %d"
                                   % (expect_groups, len(batches)))
        starts = [b["start"] for b in batches]
        if starts != sorted(starts):
            rep["problems"].append("objective_batches.csv is not in ascending `start` order")
        covered = sum(b["n_molecules"] for b in batches)
        rep["records_covered_by_batch_table"] = covered
        if n is not None and covered != n:
            rep["problems"].append("batch table covers %d records but arrays hold %d" % (covered, n))
        expected_start = 0
        for b in batches:
            if b["start"] != expected_start:
                rep["problems"].append("batch table has a gap/overlap at start=%d (expected %d)"
                                       % (b["start"], expected_start))
                break
            if b["n_views"] != 2 * b["n_molecules"]:
                rep["problems"].append("batch at start=%d records n_views=%d for %d molecules"
                                       % (b["start"], b["n_views"], b["n_molecules"]))
            expected_start += b["n_molecules"]

    # --- molecule diagnostics: ordered row/pair alignment
    if (eval_dir / "molecule_diagnostics.csv").is_file() and n is not None:
        rows = read_csv_rows(eval_dir / "molecule_diagnostics.csv")
        rep["n_molecule_diagnostic_rows"] = len(rows)
        if len(rows) != 2 * n:
            rep["problems"].append("molecule_diagnostics.csv has %d rows; expected 2 x %d views"
                                   % (len(rows), n))
        else:
            orders = {}
            for r in rows:
                orders.setdefault(int(r["view"]), []).append(int(r["sample_order"]))
            if set(orders) != {0, 1}:
                rep["problems"].append("molecule_diagnostics.csv views are %s, expected {0, 1}"
                                       % sorted(orders))
            elif orders[0] != orders[1]:
                rep["problems"].append("view-0 and view-1 rows are not paired in the same order: "
                                       "row-wise pairing of projected_view0/1 would be wrong")
            elif orders[0] != list(range(n)):
                rep["problems"].append("sample_order is not 0..%d in manifest order" % (n - 1))

    # --- numeric health of the arrays actually used by the objective
    loaded = None
    if "projected_view0.npy" in arrays and "projected_view1.npy" in arrays and n is not None:
        z0 = np.asarray(arrays["projected_view0.npy"], dtype=np.float64)
        z1 = np.asarray(arrays["projected_view1.npy"], dtype=np.float64)
        health = {}
        for tag, arr in (("projected_view0", z0), ("projected_view1", z1)):
            finite = np.isfinite(arr)
            norms = np.linalg.norm(arr, axis=1)
            health[tag] = {
                "nan_or_inf_rows": int((~finite).any(axis=1).sum()),
                "zero_rows": int((norms == 0).sum()),
                "norm_mean": float(norms.mean()), "norm_min": float(norms.min()),
                "norm_max": float(norms.max()),
                "unit_norm_within_1e-3": bool(np.allclose(norms, 1.0, atol=1e-3)),
            }
            if health[tag]["nan_or_inf_rows"]:
                rep["problems"].append("%s has %d non-finite row(s)"
                                       % (tag, health[tag]["nan_or_inf_rows"]))
            if health[tag]["zero_rows"]:
                rep["problems"].append("%s has %d zero row(s)" % (tag, health[tag]["zero_rows"]))
            if not health[tag]["unit_norm_within_1e-3"]:
                rep["warnings"].append("%s rows are not unit-norm (mean %.6f, min %.6f, max %.6f); "
                                       "the model applies F.normalize, so check provenance"
                                       % (tag, health[tag]["norm_mean"], health[tag]["norm_min"],
                                          health[tag]["norm_max"]))
        # exact-duplicate embedding rows -> identity duplicates / false negatives
        for tag, arr in (("projected_view0", z0),):
            uniq = np.unique(arr, axis=0)
            health[tag]["exact_duplicate_rows"] = int(arr.shape[0] - uniq.shape[0])
            if health[tag]["exact_duplicate_rows"]:
                rep["warnings"].append(
                    "%s contains %d exactly duplicated row(s): those molecules are false "
                    "negatives of each other under NT-Xent (recorded, not corrected)"
                    % (tag, health[tag]["exact_duplicate_rows"]))
        rep["array_health"] = health
        if not rep["problems"]:
            loaded = {"z0": z0, "z1": z1, "n": n, "summary": summary, "batches": batches,
                      "eval_dir": eval_dir}

    rep["usable"] = loaded is not None
    if not rep["usable"]:
        rep["recovery"] = recovery_command(eval_dir, summary)
    return rep, loaded


# ------------------------------------------------------------------------ step 2
def reproduce_recorded_batches(loaded, *, temperature, tol):
    """Recompute the recorded per-batch NT-Xent and retrieval from the arrays."""
    z0, z1, batches = loaded["z0"], loaded["z1"], loaded["batches"]
    rows = []
    for b in batches:
        start, size = b["start"], b["n_molecules"]
        stop = start + size
        if size < 2:
            rows.append({"start": start, "n_molecules": size, "skipped": "group of 1 has no negative"})
            continue
        out = ntxent_group(z0[start:stop], z1[start:stop], temperature=temperature)
        ret = cross_view_retrieval(z0[start:stop], z1[start:stop])
        rows.append({
            "start": start, "n_molecules": size,
            "recorded_contrastive_loss": b["contrastive_loss"],
            "recomputed_contrastive_loss": out["loss"],
            "abs_diff_loss": abs(out["loss"] - b["contrastive_loss"]),
            "recorded_positive_cosine": b["positive_projection_cosine"],
            "recomputed_positive_cosine": out["positive_cosine_mean"],
            "abs_diff_positive_cosine": abs(out["positive_cosine_mean"] - b["positive_projection_cosine"]),
            "recorded_negative_cosine_cross_view_offdiag": b["negative_projection_cosine"],
            "recomputed_cross_view_offdiag_cosine": out["cross_view_offdiag_cosine_mean"],
            "abs_diff_cross_view_offdiag_cosine": abs(out["cross_view_offdiag_cosine_mean"]
                                                      - b["negative_projection_cosine"]),
            "recorded_top1_view0_to_view1": b["contrastive_top1_view0_to_view1"],
            "recomputed_top1_view0_to_view1": ret["top1_view0_to_view1"],
            "recorded_top1_view1_to_view0": b["contrastive_top1_view1_to_view0"],
            "recomputed_top1_view1_to_view0": ret["top1_view1_to_view0"],
        })
    diffs = np.array([r["abs_diff_loss"] for r in rows if "abs_diff_loss" in r], dtype=float)
    cosd = np.array([r["abs_diff_positive_cosine"] for r in rows if "abs_diff_positive_cosine" in r],
                    dtype=float)
    top_mismatch = sum(1 for r in rows
                       if "recomputed_top1_view0_to_view1" in r
                       and (abs(r["recomputed_top1_view0_to_view1"] - r["recorded_top1_view0_to_view1"]) > 1e-9
                            or abs(r["recomputed_top1_view1_to_view0"] - r["recorded_top1_view1_to_view0"]) > 1e-9))
    verdict = {
        "n_batches_compared": int(diffs.size),
        "loss_abs_diff_max": float(diffs.max()) if diffs.size else None,
        "loss_abs_diff_mean": float(diffs.mean()) if diffs.size else None,
        "positive_cosine_abs_diff_max": float(cosd.max()) if cosd.size else None,
        "top1_direction_mismatches": int(top_mismatch),
        "tolerance_used": tol,
        "batch8_reproduced": bool(diffs.size and float(diffs.max()) <= tol),
        "interpretation":
            "The recorded values came from an fp16 forward pass reduced in float32; these are "
            "recomputed in float64 from the stored float32 arrays, so small deviations are "
            "expected. A deviation above the tolerance means the stored arrays and the recorded "
            "losses do not describe the same forward pass -- do not trust the group-448 result.",
    }
    return rows, verdict


# ------------------------------------------------------------------------ step 3
def evaluate_groups(z0, z1, *, group_size, temperature, order=None, identities=None,
                    identity_aware=False):
    """NT-Xent + retrieval over consecutive groups, full groups and remainder apart."""
    n = z0.shape[0]
    idx = np.arange(n) if order is None else np.asarray(order)
    full, remainder = group_indices(n, group_size)
    rows = []

    def one(start, stop, kind):
        sel = idx[start:stop]
        a, b = z0[sel], z1[sel]
        out = ntxent_group(a, b, temperature=temperature)
        ret = cross_view_retrieval(a, b)
        row = {"group_kind": kind, "group_index": len(rows), "start": int(start), "stop": int(stop),
               "n_molecules": out["n_molecules"], "n_views": out["n_views"],
               "n_negatives_per_anchor": out["n_negatives_per_anchor"],
               "ntxent_loss": out["loss"],
               "positive_cosine_mean": out["positive_cosine_mean"],
               "positive_cosine_min": out["positive_cosine_min"],
               "ntxent_negative_cosine_mean": out["ntxent_negative_cosine_mean"],
               "ntxent_negative_cosine_max": out["ntxent_negative_cosine_max"],
               "ntxent_negative_cosine_p99": out["ntxent_negative_cosine_p99"],
               "cross_view_offdiag_cosine_mean": out["cross_view_offdiag_cosine_mean"],
               "retrieval_n_candidates": ret["n_candidates"],
               "retrieval_chance_top1": ret["chance_top1"],
               "retrieval_top1_view0_to_view1": ret["top1_view0_to_view1"],
               "retrieval_top1_view1_to_view0": ret["top1_view1_to_view0"],
               "retrieval_top5_view0_to_view1": ret.get("top5_view0_to_view1"),
               "retrieval_top5_view1_to_view0": ret.get("top5_view1_to_view0")}
        if identity_aware and identities is not None:
            row.update({"identity_aware_ntxent_loss_DIAGNOSTIC":
                        identity_aware_ntxent(a, b, [identities[i] for i in sel],
                                              temperature=temperature)["identity_aware_loss"]})
        rows.append(row)

    for start, stop in full:
        one(start, stop, "full_group_%d" % group_size)
    n_full = len(rows)
    if remainder is not None:
        one(remainder[0], remainder[1], "remainder")

    full_losses = np.array([r["ntxent_loss"] for r in rows[:n_full]], dtype=float)
    summary = {
        "group_size": int(group_size),
        "temperature": float(temperature),
        "n_records": int(n),
        "n_full_groups": int(n_full),
        "n_records_in_full_groups": int(n_full * group_size),
        "primary_ntxent_loss_mean_over_full_groups": float(full_losses.mean()) if n_full else None,
        "primary_ntxent_loss_std_over_full_groups": float(full_losses.std(ddof=1)) if n_full > 1 else None,
        "primary_ntxent_loss_min": float(full_losses.min()) if n_full else None,
        "primary_ntxent_loss_max": float(full_losses.max()) if n_full else None,
        "negatives_per_anchor": int(2 * group_size - 2),
        "retrieval_candidates_per_query": int(group_size),
    }
    if remainder is not None:
        rem = rows[n_full]
        summary["remainder"] = {
            "n_molecules": rem["n_molecules"],
            "ntxent_loss": rem["ntxent_loss"],
            "negatives_per_anchor": rem["n_negatives_per_anchor"],
            "note": "Reported separately. A smaller group has fewer negatives, so its NT-Xent is "
                    "systematically lower and must NOT be averaged into the group-%d result."
                    % group_size,
        }
    else:
        summary["remainder"] = None
    return rows, summary


# ------------------------------------------------------------------------ main
GROUP_FIELDS = ["group_kind", "group_index", "start", "stop", "n_molecules", "n_views",
                "n_negatives_per_anchor", "ntxent_loss", "positive_cosine_mean",
                "positive_cosine_min", "ntxent_negative_cosine_mean",
                "ntxent_negative_cosine_max", "ntxent_negative_cosine_p99",
                "cross_view_offdiag_cosine_mean", "retrieval_n_candidates",
                "retrieval_chance_top1", "retrieval_top1_view0_to_view1",
                "retrieval_top1_view1_to_view0", "retrieval_top5_view0_to_view1",
                "retrieval_top5_view1_to_view0", "identity_aware_ntxent_loss_DIAGNOSTIC"]

REPRO_FIELDS = ["start", "n_molecules", "skipped", "recorded_contrastive_loss",
                "recomputed_contrastive_loss", "abs_diff_loss", "recorded_positive_cosine",
                "recomputed_positive_cosine", "abs_diff_positive_cosine",
                "recorded_negative_cosine_cross_view_offdiag",
                "recomputed_cross_view_offdiag_cosine", "abs_diff_cross_view_offdiag_cosine",
                "recorded_top1_view0_to_view1", "recomputed_top1_view0_to_view1",
                "recorded_top1_view1_to_view0", "recomputed_top1_view1_to_view0"]


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", action="append", required=True, metavar="LABEL=PATH",
                   help="an existing batch-8 evaluation folder, e.g. "
                        "validation=/project/.../full_10k_batch8 (repeatable)")
    p.add_argument("--out", required=True, type=Path,
                   help="NEW output root; input folders are never modified")
    p.add_argument("--group-size", type=int, default=448,
                   help="contrastive group size (default 448: the historical training batch)")
    p.add_argument("--temperature", type=float, default=TEMPERATURE)
    p.add_argument("--model-label", default="CMRI_model-General",
                   help="display name recorded in the outputs")
    p.add_argument("--expect-records", type=int, default=None,
                   help="refuse a split that does not have exactly this many records")
    p.add_argument("--repro-tolerance", type=float, default=1e-3,
                   help="max |recorded - recomputed| batch-8 NT-Xent accepted as reproduced")
    p.add_argument("--inventory-only", action="store_true",
                   help="run provenance/integrity checks and stop")
    p.add_argument("--allow-changed-hashes", action="store_true",
                   help="downgrade a checkpoint/manifest hash mismatch to a warning (document why)")
    p.add_argument("--regroup-seeds", default="", metavar="S1,S2",
                   help="optional seeded-permutation sensitivity analysis (separately labelled)")
    p.add_argument("--identity-column", default=None, metavar="COL",
                   help="column of the manifest sample_metadata.csv holding molecular identity; "
                        "enables the OPTIONAL identity-aware diagnostic")
    p.add_argument("--force", action="store_true",
                   help="overwrite an existing output folder for this model label")
    return p


def load_identities(summary, column, n):
    manifest = (summary or {}).get("manifest")
    if not manifest or not Path(manifest).is_file():
        return None, "manifest %r not reachable; identity-aware diagnostic skipped" % manifest
    rows = read_csv_rows(manifest)[:n]
    if len(rows) != n:
        return None, "manifest has %d rows for %d records; identity diagnostic skipped" % (len(rows), n)
    if column not in (rows[0] if rows else {}):
        return None, "manifest has no column %r (available: %s)" % (column, sorted(rows[0]))
    return [r[column] for r in rows], None


def main(argv=None):
    args = build_parser().parse_args(argv)
    out_root = Path(args.out) / args.model_label
    if out_root.exists() and any(out_root.iterdir()) and not args.force:
        raise SystemExit("ERROR: %s already exists and is not empty. Use a new --out, a new "
                         "--model-label, or --force (which only overwrites THIS new folder; "
                         "historical batch-8 outputs are never touched)." % out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    pairs = []
    for spec in args.eval_dir:
        if "=" not in spec:
            raise SystemExit("ERROR: --eval-dir must be LABEL=PATH, got %r" % spec)
        label, path = spec.split("=", 1)
        pairs.append((label.strip(), path.strip()))

    expect_groups = None
    if args.expect_records:
        expect_groups = -(-args.expect_records // 8)

    report = {
        "schema": SCHEMA_VERSION,
        "generated_utc": utc_now(),
        "model_label": args.model_label,
        "evaluation_kind": "FROZEN REGROUPED EVALUATION (group size %d)" % args.group_size,
        "not_a_training_trajectory":
            "These numbers are one fixed checkpoint re-scored on a fixed held-out manifest in "
            "consecutive manifest order. They are not the historical training loss curve, not the "
            "exact training batch composition (training used epoch-shuffled batches), and not a "
            "re-measurement of the historical total weighted validation loss.",
        "group_size": args.group_size,
        "temperature": args.temperature,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "executable": sys.executable,
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
        "splits": {},
    }

    exit_code = 0
    for label, path in pairs:
        rep, loaded = inventory(path, label, expect_records=args.expect_records,
                                expect_groups=expect_groups,
                                strict_hashes=not args.allow_changed_hashes)
        split_out = out_root / label
        split_out.mkdir(parents=True, exist_ok=True)
        entry = {"inventory": rep}

        if loaded is None or args.inventory_only:
            if loaded is None:
                entry["status"] = "BLOCKED"
                entry["blocker"] = rep["problems"]
                exit_code = 2
                print("[%s] BLOCKED: %s" % (label, "; ".join(rep["problems"])), file=sys.stderr)
            else:
                entry["status"] = "INVENTORY_ONLY"
                print("[%s] inventory OK (%d records)" % (label, loaded["n"]))
            report["splits"][label] = entry
            write_json(split_out / "inventory.json", rep)
            continue

        repro_rows, repro = reproduce_recorded_batches(
            loaded, temperature=args.temperature, tol=args.repro_tolerance)
        write_csv(split_out / "batch8_reproduction.csv", repro_rows, REPRO_FIELDS)
        entry["batch8_reproduction"] = repro
        if not repro["batch8_reproduced"]:
            print("[%s] WARNING: batch-8 reproduction exceeded tolerance (max |diff| = %s > %s)"
                  % (label, repro["loss_abs_diff_max"], args.repro_tolerance), file=sys.stderr)
            exit_code = max(exit_code, 1)

        identities = None
        if args.identity_column:
            identities, why = load_identities(loaded["summary"], args.identity_column, loaded["n"])
            if why:
                rep["warnings"].append(why)

        rows, summary = evaluate_groups(
            loaded["z0"], loaded["z1"], group_size=args.group_size,
            temperature=args.temperature, identities=identities,
            identity_aware=bool(identities))
        write_csv(split_out / ("groups_%d.csv" % args.group_size), rows, GROUP_FIELDS)
        entry["group_%d" % args.group_size] = summary

        # batch-8 regrouping of the same arrays, for an explicit side-by-side
        rows8, summary8 = evaluate_groups(loaded["z0"], loaded["z1"], group_size=8,
                                          temperature=args.temperature)
        write_csv(split_out / "groups_8_recomputed.csv", rows8, GROUP_FIELDS)
        entry["group_8_recomputed"] = summary8
        entry["group_size_effect"] = {
            "group_8_mean_ntxent": summary8["primary_ntxent_loss_mean_over_full_groups"],
            "group_%d_mean_ntxent" % args.group_size:
                summary["primary_ntxent_loss_mean_over_full_groups"],
            "note": "NT-Xent is monotone in the number of negatives (14 per anchor at group 8, "
                    "%d at group %d). The difference between these two rows is the group-size "
                    "effect, not a change in the model."
                    % (2 * args.group_size - 2, args.group_size),
        }

        if args.regroup_seeds.strip():
            sens = []
            for seed in [int(s) for s in args.regroup_seeds.split(",") if s.strip()]:
                order = np.random.default_rng(seed).permutation(loaded["n"])
                _, s = evaluate_groups(loaded["z0"], loaded["z1"], group_size=args.group_size,
                                       temperature=args.temperature, order=order)
                sens.append({"seed": seed,
                             "ntxent_loss_mean_over_full_groups":
                                 s["primary_ntxent_loss_mean_over_full_groups"],
                             "ntxent_loss_std_over_full_groups":
                                 s["primary_ntxent_loss_std_over_full_groups"]})
            entry["regrouping_sensitivity_SECONDARY"] = {
                "label": "SECONDARY sensitivity analysis -- seeded regrouping, not the primary result",
                "method": "numpy.random.default_rng(seed).permutation(n), then consecutive groups",
                "runs": sens,
            }

        entry["status"] = "COMPLETE"
        entry["negative_definitions"] = {
            "ntxent_negative_cosine_*":
                "the objective's negatives: for each of the 2B anchors, the 2B-2 other views "
                "(within-view and cross-view). %d per anchor at group %d."
                % (2 * args.group_size - 2, args.group_size),
            "cross_view_offdiag_cosine_*":
                "mean of the off-diagonal of z0 @ z1.T only (B^2-B values). This is what the "
                "historical batch-8 evaluator wrote as `negative_projection_cosine`; a strict "
                "subset of the objective's negatives.",
            "false_negative_caveat":
                "NT-Xent counts every non-paired view as a negative, including duplicate or "
                "stereo/protonation-variant molecules in the same group. Those are FALSE "
                "NEGATIVES: the objective is penalised for not separating molecules that are in "
                "fact the same. The original negative policy is preserved here (a reproduction "
                "must not change the objective); see identity_aware_ntxent_loss_DIAGNOSTIC "
                "(optional, separately labelled) for the size of that effect, and "
                "array_health.projected_view0.exact_duplicate_rows in inventory.json for how "
                "many exactly duplicated embedding rows this split contains.",
        }
        report["splits"][label] = entry
        write_json(split_out / "inventory.json", rep)
        write_json(split_out / "summary.json", entry)
        print("[%s] group-%d NT-Xent mean over %d full groups: %.6f   (remainder %s)"
              % (label, args.group_size, summary["n_full_groups"],
                 summary["primary_ntxent_loss_mean_over_full_groups"],
                 (summary["remainder"] or {}).get("n_molecules", "none")))

    report["completion"] = {
        "splits_complete": sorted(k for k, v in report["splits"].items() if v["status"] == "COMPLETE"),
        "splits_blocked": sorted(k for k, v in report["splits"].items() if v["status"] == "BLOCKED"),
        "exit_code": exit_code,
    }
    write_json(out_root / "completion_report.json", report)
    print("\nWrote %s" % (out_root / "completion_report.json"))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

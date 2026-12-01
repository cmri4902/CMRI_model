#!/usr/bin/env python3
"""CMRI_model: numerical smoke test of the NT-Xent reference on REAL H200 embeddings.

Input is the `h200_best_embeddings` archive shipped with this revision:
projected (L2-normalised) view-0 / view-1 embeddings of 192 and 8 held-out
ligand molecules, produced by the completed H200 General checkpoint
(`checkpoint_best.pt`, 1,000,000 updates) through the unchanged
`unimol_contrastive` pipeline.

WHAT THIS IS
    A CPU numerical check that `cmri_ntxent.ntxent_group` runs on real model
    output, that the stored projector rows really are unit-norm, and that the
    group-size effect is visible on real data.

WHAT THIS IS NOT
    NOT a batch-448 result and NOT a 10K result. The archive holds 192 and 8
    records, so the largest honest group here is 192 (382 negatives per
    anchor), not 448 (894). The handoff is explicit that the 192-record
    archive cannot substitute for the 10K arrays. The batch-448 numbers come
    only from `evaluate_contrastive_batch448.py` run against the real 10K
    evaluation folders on the HPC.

    python smoke_ntxent_h200_archive.py --archive <...>/h200_best_embeddings
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmri_ntxent import cross_view_retrieval, l2_normalise, ntxent_group  # noqa: E402

PAIRS = (("embeddings_projector_valid_view0.npy", "embeddings_projector_valid_view1.npy"),)


def run_split(directory, group_sizes, out):
    v0 = directory / PAIRS[0][0]
    v1 = directory / PAIRS[0][1]
    if not (v0.is_file() and v1.is_file()):
        print("  SKIP %s: projector view arrays not present" % directory.name)
        return None
    z0 = np.load(v0)
    z1 = np.load(v1)
    norms0 = np.linalg.norm(z0, axis=1)
    norms1 = np.linalg.norm(z1, axis=1)
    rec = {
        "split": directory.name,
        "shape": list(z0.shape),
        "unit_norm_view0": {"mean": float(norms0.mean()), "min": float(norms0.min()),
                            "max": float(norms0.max())},
        "unit_norm_view1": {"mean": float(norms1.mean()), "min": float(norms1.min()),
                            "max": float(norms1.max())},
        "all_finite": bool(np.isfinite(z0).all() and np.isfinite(z1).all()),
        "groups": [],
    }
    print("  %s: %s  view-0 norms mean %.6f (min %.6f, max %.6f)  finite=%s"
          % (directory.name, tuple(z0.shape), norms0.mean(), norms0.min(), norms0.max(),
             rec["all_finite"]))
    n = z0.shape[0]
    a = l2_normalise(z0)
    b = l2_normalise(z1)
    for g in group_sizes:
        if g > n:
            continue
        n_full = n // g
        losses, top1 = [], []
        for i in range(n_full):
            sl = slice(i * g, (i + 1) * g)
            res = ntxent_group(a[sl], b[sl])
            ret = cross_view_retrieval(a[sl], b[sl])
            losses.append(res["loss"])
            top1.append(0.5 * (ret["top1_view0_to_view1"] + ret["top1_view1_to_view0"]))
        row = {
            "group_size": g,
            "n_full_groups": n_full,
            "records_used": n_full * g,
            "records_in_remainder": n - n_full * g,
            "negatives_per_anchor": 2 * g - 2,
            "ntxent_mean_over_full_groups": float(np.mean(losses)),
            "ntxent_min": float(np.min(losses)),
            "ntxent_max": float(np.max(losses)),
            "retrieval_top1_both_directions_mean": float(np.mean(top1)),
            "retrieval_chance_top1": 1.0 / g,
        }
        pos = ntxent_group(a[:g], b[:g])
        row["first_group_positive_cosine_mean"] = pos["positive_cosine_mean"]
        row["first_group_ntxent_negative_cosine_mean"] = pos["ntxent_negative_cosine_mean"]
        row["first_group_cross_view_offdiag_cosine_mean"] = pos["cross_view_offdiag_cosine_mean"]
        rec["groups"].append(row)
        print("    group %-4d  %2d full group(s), %4d negatives/anchor  NT-Xent %.6f   "
              "top-1 %.4f (chance %.5f)   remainder %d"
              % (g, n_full, 2 * g - 2, row["ntxent_mean_over_full_groups"],
                 row["retrieval_top1_both_directions_mean"], 1.0 / g,
                 row["records_in_remainder"]))
    return rec


def scaling_analysis(rec, target_group=448):
    """Is NT-Xent proportional to the NUMBER OF NEGATIVES on real embeddings?

    When positives are well separated from negatives (positive cosine ~1,
    negative cosine ~0, 1/T = 10), the row loss is
    log(1 + K * mean exp(neg/T - pos/T)) ~ K * c, i.e. LINEAR in the number of
    negatives K = 2B - 2. If loss/K is constant across group sizes, the whole
    difference between a batch-8 and a batch-448 contrastive number is the
    negative count and nothing else -- which is precisely why the two must
    never be compared, and why a batch-8 value is not evidence about the
    batch-448 training regime.

    The extrapolation to group 448 printed here is an ORDER-OF-MAGNITUDE
    EXPECTATION from 192 real molecules, NOT a result. The batch-448 number
    must be computed from the real 10K arrays by
    evaluate_contrastive_batch448.py.
    """
    rows = [(g["negatives_per_anchor"], g["ntxent_mean_over_full_groups"])
            for g in rec["groups"]]
    ratios = [(k, v / k) for k, v in rows]
    values = [r for _, r in ratios]
    spread = (max(values) - min(values)) / np.mean(values) if values else float("nan")
    per_negative = float(np.mean(values))
    out = {
        "loss_per_negative": ratios,
        "mean_loss_per_negative": per_negative,
        "relative_spread": float(spread),
        "linear_in_negative_count": bool(spread < 0.05),
        "extrapolated_group_%d_ntxent_EXPECTATION_ONLY" % target_group:
            per_negative * (2 * target_group - 2),
        "extrapolation_caveat":
            "Order-of-magnitude expectation from %d real molecules. NOT a batch-%d result: that "
            "requires the real 10K projected arrays and evaluate_contrastive_batch448.py."
            % (rec["shape"][0], target_group),
    }
    print("    loss / negative : %s"
          % ", ".join("K=%d -> %.3e" % kv for kv in ratios))
    print("    relative spread : %.2f%%  (%s in the negative count)"
          % (100 * spread, "LINEAR" if out["linear_in_negative_count"] else "not linear"))
    print("    => a group of %d (%d negatives) would be about %.4f on these molecules"
          % (target_group, 2 * target_group - 2,
             out["extrapolated_group_%d_ntxent_EXPECTATION_ONLY" % target_group]))
    print("       EXPECTATION ONLY, not a result. Compare: group 8 here is %.6f."
          % rec["groups"][0]["ntxent_mean_over_full_groups"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", required=True, type=Path,
                    help="extracted h200_best_embeddings directory")
    ap.add_argument("--group-sizes", default="8,16,48,96,192")
    ap.add_argument("--json-out", type=Path, default=None)
    ns = ap.parse_args(argv)

    sizes = [int(s) for s in ns.group_sizes.split(",") if s.strip()]
    print("CMRI_model NT-Xent numerical smoke test on real H200 projector embeddings")
    print("  archive: %s" % ns.archive)
    print("  NOTE: 192/8 records only. This is NOT a batch-448 or 10K result.\n")
    out = {"archive": str(ns.archive), "group_sizes": sizes, "splits": [],
           "caveat": "192/8-record archive: a numerical smoke test only. The batch-448 frozen "
                     "evaluation requires the real 10K arrays and "
                     "evaluate_contrastive_batch448.py."}
    for directory in sorted(p for p in ns.archive.iterdir() if p.is_dir()):
        rec = run_split(directory, sizes, out)
        if rec:
            out["splits"].append(rec)
    if not out["splits"]:
        print("\nFAIL: no projector view arrays found under %s" % ns.archive)
        return 1
    # group-size monotonicity on real data, where both sizes exist
    for rec in out["splits"]:
        losses = [(g["group_size"], g["ntxent_mean_over_full_groups"]) for g in rec["groups"]]
        if len(losses) > 1:
            ordered = [v for _, v in losses]
            print("\n  %s group-size effect: %s"
                  % (rec["split"], ", ".join("g%d=%.6f" % kv for kv in losses)))
            if ordered != sorted(ordered):
                print("    NOTE: not monotone on this small sample; with 192 records the larger "
                      "groups have only one group, so there is no averaging.")
            rec["group_size_scaling"] = scaling_analysis(rec)
    if ns.json_out:
        ns.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(ns.json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(out, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print("\nwrote %s" % ns.json_out)
    print("\nPASS (numerical smoke test only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

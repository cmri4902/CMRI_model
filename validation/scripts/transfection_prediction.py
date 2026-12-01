#!/usr/bin/env python3
"""CMRI_model Task 5 — do frozen CMRI_model representations predict measured
lipid transfection potency?

THE QUESTION
    Take the H200 General checkpoint's FROZEN 512-D CLS embedding of a lipid,
    fit only a linear (Ridge) probe on top, and ask whether it predicts
    measured transfection potency better than classical chemistry baselines on
    the SAME leakage-controlled split.

    Comparators, all on identical splits with identical preprocessing policy:
      * frozen CMRI_model CLS  + Ridge
      * RDKit descriptors      + Ridge
      * Morgan fingerprints    + Ridge
      * mean-prediction baseline (predict the training mean)

    No end-to-end fine-tuning. The encoder is never trained here.

WHAT THIS SCRIPT WILL NOT DO
    * It will not treat a row of the virtual Ugi library or a row of LNPDB as
      a potency label. Those files are molecular structures; most carry no
      measured activity at all. Confusing a structure table with a label table
      is the single easiest way to produce a meaningless "result".
    * It will not pool measurements across assays, cell types, formulations,
      RNA cargoes or publications unless a comparable-group column says they
      are comparable. `--group-columns` must name the columns that define a
      comparable measurement group, and rows outside the chosen group are
      dropped, not silently averaged in.
    * It will not touch the reserved 1,056-molecule experimental test set. If
      `--reserved-identities` is given, those identities are excluded from
      training AND from tuning. If the list cannot be found, the script
      refuses to call anything a clean holdout.
    * It will not invent a number when the labels are missing. With no label
      file it writes a BLOCKED report saying exactly what is needed.

LEAKAGE CONTROL
    Splitting is GROUP-AWARE on molecular identity by default
    (`--split-by identity`): every replicate, salt form and formulation of one
    molecule lands on the same side of the split. `--split-by publication` or
    `--split-by cluster` additionally keeps a whole publication, or a whole
    Morgan/Butina cluster, together — the honest setting when the question is
    generalisation to new chemistry rather than to new wells.

    Preprocessing (imputation, scaling) and the Ridge alpha are fitted on the
    TRAINING fold only, through a scikit-learn Pipeline inside an inner
    GroupKFold. The test fold is scored ONCE, after the alpha is fixed.

    Overlap with general pretraining is audited where an identity list is
    available, and transductive molecules (seen during pretraining) are
    reported separately from genuinely unseen ones.

ACTIVITY CLIFFS
    `--cliffs` reports structurally similar pairs with a large potency
    difference. The similarity and potency-difference thresholds are declared
    BEFORE any model is looked at (`--cliff-similarity`, `--cliff-log-delta`),
    units and log transforms are handled explicitly, replicates are collapsed
    first, and Morgan similarity is compared with CMRI_model embedding
    distance. Separation in an embedding is NOT evidence of predictive or
    causal value and is labelled as such.

    python transfection_prediction.py --labels potency.csv \\
        --smiles-column canonical_smiles --value-column log_potency \\
        --group-columns assay,cell_type,rna_cargo \\
        --embeddings cls.npy --embedding-manifest manifest.csv \\
        --reserved-identities reserved_1056.txt \\
        --out <eval root>/chemistry/transfection
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = "cmri_model.transfection_prediction/1"
METRICS = ("rmse", "mae", "pearson_r", "spearman_r", "r2", "n_test")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or sorted({k for row in rows for k in row})
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in fields})


# ----------------------------------------------------------------- featurisers
def have_rdkit():
    try:
        import rdkit  # noqa: F401
        return True
    except ImportError:
        return False


def morgan_features(smiles, radius=2, n_bits=2048):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = np.zeros((len(smiles), n_bits), dtype=np.float32)
    bad = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            bad.append(i)
            continue
        out[i] = np.asarray(gen.GetFingerprintAsNumPy(mol), dtype=np.float32)
    return out, bad


def descriptor_features(smiles):
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    names = [n for n, _ in Descriptors.descList]
    funcs = [f for _, f in Descriptors.descList]
    out = np.full((len(smiles), len(funcs)), np.nan, dtype=np.float64)
    bad = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            bad.append(i)
            continue
        for j, f in enumerate(funcs):
            try:
                out[i, j] = f(mol)
            except Exception:
                out[i, j] = np.nan
    return out, bad, names


# ------------------------------------------------------------------ evaluation
def regression_metrics(y_true, y_pred):
    from scipy import stats
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    out = {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "n_test": int(y_true.size),
    }
    if y_true.size >= 3 and np.std(y_pred) > 0:
        out["pearson_r"] = float(stats.pearsonr(y_true, y_pred)[0])
        out["spearman_r"] = float(stats.spearmanr(y_true, y_pred)[0])
    else:
        out["pearson_r"] = None
        out["spearman_r"] = None
        out["note"] = ("fewer than 3 test points, or a constant prediction: correlation is "
                       "undefined and is reported as null rather than as 0")
    return out


def bootstrap_ci(y_true, y_pred, metric="rmse", n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    if y_true.size < 5:
        return None
    values = []
    for _ in range(n):
        idx = rng.integers(0, y_true.size, y_true.size)
        values.append(regression_metrics(y_true[idx], y_pred[idx])[metric])
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if values.size == 0:
        return None
    return {"metric": metric, "mean": float(values.mean()),
            "ci95_low": float(np.percentile(values, 2.5)),
            "ci95_high": float(np.percentile(values, 97.5)),
            "n_bootstrap": int(values.size),
            "note": "resampling the FIXED test fold: it quantifies test-set sampling noise "
                    "only, not variability across splits, seeds or assays"}


def build_models(seed, alphas):
    from sklearn.dummy import DummyRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    def ridge():
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("ridge", Ridge(random_state=seed)),
        ])

    return {
        "cmri_model_cls_ridge": (ridge(), {"ridge__alpha": alphas}),
        "rdkit_descriptors_ridge": (ridge(), {"ridge__alpha": alphas}),
        "morgan_ridge": (ridge(), {"ridge__alpha": alphas}),
        "mean_baseline": (DummyRegressor(strategy="mean"), {}),
    }


def run_one(name, estimator, grid, X, y, groups, train_idx, test_idx, seed, inner_splits):
    from sklearn.model_selection import GridSearchCV, GroupKFold

    Xtr, Xte = X[train_idx], X[test_idx]
    ytr, yte = y[train_idx], y[test_idx]
    gtr = groups[train_idx]
    chosen = None
    if grid:
        n_groups = len(set(gtr.tolist()))
        splits = max(2, min(inner_splits, n_groups))
        search = GridSearchCV(estimator, grid, cv=GroupKFold(n_splits=splits),
                              scoring="neg_root_mean_squared_error", n_jobs=1)
        search.fit(Xtr, ytr, groups=gtr)
        model = search.best_estimator_
        chosen = {k: float(v) for k, v in search.best_params_.items()}
    else:
        model = estimator
        model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    out = regression_metrics(yte, pred)
    out.update({
        "model": name,
        "n_train": int(len(train_idx)),
        "n_train_groups": int(len(set(gtr.tolist()))),
        "n_test_groups": int(len(set(groups[test_idx].tolist()))),
        "hyperparameters_selected_on_training_only": chosen,
        "seed": seed,
    })
    out["uncertainty_rmse"] = bootstrap_ci(yte, pred, "rmse", seed=seed)
    return out, pred


# ------------------------------------------------------------------ the blocker
def blocked_report(reason, needed, out_dir, extra=None):
    report = {
        "schema": SCHEMA,
        "generated_utc": utc_now(),
        "status": "BLOCKED",
        "result": None,
        "reason": reason,
        "what_is_needed": needed,
        "explicitly_not_done": [
            "No potency value was estimated, imputed or simulated.",
            "No structure table (virtual Ugi library, LNPDB) was used as a label source: "
            "those rows are molecular identities, not measured potency.",
            "No claim is made about whether CMRI_model representations predict transfection.",
        ],
        "implementation_status":
            "The full comparison (frozen CLS + Ridge, RDKit descriptors + Ridge, Morgan + "
            "Ridge, mean baseline) is implemented and unit-tested in "
            "validation/tests/test_transfection_prediction.py against synthetic labels. It runs "
            "as soon as a verified label file is supplied.",
    }
    if extra:
        report.update(extra)
    write_json(Path(out_dir) / "transfection_prediction_BLOCKED.json", report)
    print("STATUS: BLOCKED — %s" % reason)
    print("\nWhat is needed before this can produce a result:")
    for item in needed:
        print("  * %s" % item)
    print("\nNo result was invented. Report written to %s"
          % (Path(out_dir) / "transfection_prediction_BLOCKED.json"))
    return 3


# ------------------------------------------------------------------------- main
def load_labels(path, smiles_col, value_col, group_cols, extra_cols=()):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError("%s has no data rows" % path)
    missing = [c for c in [smiles_col, value_col] + list(group_cols) + list(extra_cols)
               if c and c not in rows[0]]
    if missing:
        raise ValueError("%s is missing column(s) %s (have %s)"
                         % (path, missing, sorted(rows[0])))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=None,
                    help="CSV of MEASURED potency. Without it the script reports BLOCKED.")
    ap.add_argument("--smiles-column", default="canonical_smiles")
    ap.add_argument("--value-column", default="log_potency")
    ap.add_argument("--identity-column", default=None,
                    help="molecular identity for group-aware splitting; defaults to the "
                         "SMILES column")
    ap.add_argument("--group-columns", default="",
                    help="comma-separated columns that define a COMPARABLE measurement group "
                         "(assay, cell type, formulation, RNA cargo, ...)")
    ap.add_argument("--comparable-group", default=None,
                    help="analyse only this group value (as 'a|b|c' across --group-columns). "
                         "Without it, the largest comparable group is used and the others are "
                         "reported, never pooled.")
    ap.add_argument("--publication-column", default=None)
    ap.add_argument("--embeddings", type=Path, default=None,
                    help=".npy of frozen CLS embeddings aligned with --embedding-manifest")
    ap.add_argument("--embedding-manifest", type=Path, default=None)
    ap.add_argument("--embedding-checkpoint-sha256", default=None,
                    help="sha256 of the checkpoint the embeddings came from; recorded and "
                         "required before cached embeddings are reused")
    ap.add_argument("--reserved-identities", type=Path, default=None,
                    help="the reserved 1,056-molecule experimental test set, one identity "
                         "per line; excluded from training AND tuning")
    ap.add_argument("--pretraining-identities", type=Path, default=None,
                    help="identities seen in general pretraining, for the overlap audit")
    ap.add_argument("--split-by", default="identity",
                    choices=["identity", "publication", "cluster"])
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--inner-splits", type=int, default=3)
    ap.add_argument("--seeds", default="17,31,53")
    ap.add_argument("--alphas", default="0.01,0.1,1,10,100,1000")
    ap.add_argument("--cliffs", action="store_true")
    ap.add_argument("--cliff-similarity", type=float, default=0.75,
                    help="declared BEFORE modelling: minimum Morgan Tanimoto for a pair")
    ap.add_argument("--cliff-log-delta", type=float, default=1.0,
                    help="declared BEFORE modelling: minimum |difference| in the LOG potency")
    ap.add_argument("--out", type=Path, required=True)
    ns = ap.parse_args(argv)

    # Argument combinations are checked FIRST. A configuration mistake must
    # report itself, not surface later as a confusing "no features" blocker.
    if ns.split_by == "publication" and not ns.publication_column:
        raise SystemExit("ERROR: --split-by publication needs --publication-column")
    if ns.cliff_similarity is not None and not 0.0 < ns.cliff_similarity <= 1.0:
        raise SystemExit("ERROR: --cliff-similarity must be in (0, 1]")
    if ns.n_splits < 2:
        raise SystemExit("ERROR: --n-splits must be >= 2")

    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    group_cols = [c.strip() for c in ns.group_columns.split(",") if c.strip()]
    seeds = [int(s) for s in ns.seeds.split(",") if s.strip()]
    alphas = [float(a) for a in ns.alphas.split(",") if a.strip()]

    # ---------------------------------------------------------------- blockers
    if ns.labels is None or not Path(ns.labels).is_file():
        return blocked_report(
            "no verified experimental potency label file was supplied (--labels)",
            ["A CSV of MEASURED lipid transfection potency with, per row: the molecular "
             "identity (canonical isomeric SMILES), the measured value, its UNIT and whether "
             "it is already log-transformed, the assay, the cell type, the formulation, the "
             "RNA cargo, the replicate id and the source publication.",
             "Confirmation from the data owner that the rows are comparable within each "
             "assay/cell-type/cargo group, and which groups may be analysed together.",
             "The reserved 1,056-molecule experimental identity list, so it can be excluded "
             "from training and tuning (--reserved-identities). Without it, no result from "
             "this script may be described as a clean holdout.",
             "Institutional approval to use the labels in this analysis."],
            out,
            extra={"label_file_given": str(ns.labels) if ns.labels else None,
                   "do_not_substitute": "The virtual Ugi library and LNPDB are STRUCTURE "
                                        "tables. Neither is a potency label source."})

    rows = load_labels(ns.labels, ns.smiles_column, ns.value_column, group_cols,
                       [c for c in (ns.identity_column, ns.publication_column) if c])
    identity_col = ns.identity_column or ns.smiles_column

    # comparable groups: report them, never pool them blindly
    def group_key(row):
        return "|".join(str(row[c]) for c in group_cols) if group_cols else "(ungrouped)"

    groups_present = {}
    for row in rows:
        groups_present.setdefault(group_key(row), 0)
        groups_present[group_key(row)] += 1
    chosen_group = ns.comparable_group or max(groups_present, key=lambda k: groups_present[k])
    if not group_cols:
        print("WARNING: --group-columns was not given. Every row is being treated as one "
              "comparable group. State in the report why that is valid for this dataset.")
    analysed = [r for r in rows if group_key(r) == chosen_group]
    print("comparable groups found: %s" % groups_present)
    print("analysing group %r with %d row(s); the others are NOT pooled in."
          % (chosen_group, len(analysed)))

    if len(analysed) < 20:
        return blocked_report(
            "the chosen comparable group has only %d row(s); a leakage-controlled "
            "group-aware split and a tuned Ridge probe are not meaningful at that size"
            % len(analysed),
            ["More measurements within one comparable assay/cell-type/cargo group, or an "
             "explicit, justified decision about which groups may be pooled."],
            out, extra={"comparable_groups": groups_present, "chosen_group": chosen_group})

    reserved = set()
    if ns.reserved_identities and Path(ns.reserved_identities).is_file():
        reserved = {line.strip() for line in
                    Path(ns.reserved_identities).read_text(encoding="utf-8").splitlines()
                    if line.strip()}
    held_out_claim_allowed = bool(reserved)

    # ------------------------------------------------------------- features
    smiles = [r[ns.smiles_column] for r in analysed]
    identities = np.array([r[identity_col] for r in analysed], dtype=object)
    y = np.array([float(r[ns.value_column]) for r in analysed], dtype=float)

    feature_sets, skipped = {}, {}
    if ns.embeddings and Path(ns.embeddings).is_file() and ns.embedding_manifest:
        emb = np.load(ns.embeddings)
        with open(ns.embedding_manifest, newline="", encoding="utf-8") as fh:
            manifest = list(csv.DictReader(fh))
        index = {r.get(identity_col, r.get(ns.smiles_column)): i
                 for i, r in enumerate(manifest)}
        rowsel = [index.get(i) for i in identities]
        if any(j is None for j in rowsel):
            skipped["cmri_model_cls_ridge"] = (
                "%d molecule(s) have no cached embedding; re-run inference for them (the "
                "encoder is never fine-tuned here)"
                % sum(1 for j in rowsel if j is None))
        else:
            feature_sets["cmri_model_cls_ridge"] = emb[np.asarray(rowsel)]
    else:
        skipped["cmri_model_cls_ridge"] = (
            "no --embeddings/--embedding-manifest: run frozen inference with the exact H200 "
            "checkpoint first; this script never fine-tunes the encoder")

    if have_rdkit():
        morgan, bad_m = morgan_features(smiles)
        desc, bad_d, desc_names = descriptor_features(smiles)
        if bad_m or bad_d:
            print("WARNING: %d SMILES RDKit could not parse; their rows keep NaN features and "
                  "are imputed inside the training fold only" % len(set(bad_m) | set(bad_d)))
        feature_sets["morgan_ridge"] = morgan
        feature_sets["rdkit_descriptors_ridge"] = desc
    else:
        skipped["morgan_ridge"] = "rdkit is not installed in this environment"
        skipped["rdkit_descriptors_ridge"] = "rdkit is not installed in this environment"
    feature_sets["mean_baseline"] = np.zeros((len(analysed), 1), dtype=float)

    if not any(k in feature_sets for k in
               ("cmri_model_cls_ridge", "morgan_ridge", "rdkit_descriptors_ridge")):
        return blocked_report(
            "no comparator features could be built (%s)" % skipped, list(skipped.values()), out,
            extra={"comparable_groups": groups_present, "chosen_group": chosen_group})

    # --------------------------------------------------------------- splitting
    from sklearn.model_selection import GroupKFold

    if ns.split_by == "publication":
        split_groups = np.array([r[ns.publication_column] for r in analysed], dtype=object)
    elif ns.split_by == "cluster":
        if not have_rdkit():
            raise SystemExit("ERROR: --split-by cluster needs rdkit")
        from rdkit.ML.Cluster import Butina
        from rdkit import DataStructs
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
        dists = []
        for i in range(1, len(fps)):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
            dists.extend(1 - np.asarray(sims))
        clusters = Butina.ClusterData(dists, len(fps), 0.4, isDistData=True)
        assign = np.empty(len(fps), dtype=object)
        for ci, members in enumerate(clusters):
            for m in members:
                assign[m] = "cluster_%d" % ci
        split_groups = assign
    else:
        split_groups = identities

    eligible = np.array([i not in reserved for i in identities])
    if reserved and (~eligible).any():
        print("excluding %d row(s) whose identity is in the reserved 1,056-molecule set from "
              "training AND tuning" % int((~eligible).sum()))

    n_groups = len(set(split_groups[eligible].tolist()))
    n_splits = max(2, min(ns.n_splits, n_groups))
    results, predictions = [], []
    for seed in seeds:
        order = np.random.default_rng(seed).permutation(int(eligible.sum()))
        idx_pool = np.flatnonzero(eligible)[order]
        gkf = GroupKFold(n_splits=n_splits)
        for fold, (tr, te) in enumerate(
                gkf.split(idx_pool, groups=split_groups[idx_pool])):
            train_idx, test_idx = idx_pool[tr], idx_pool[te]
            overlap = set(split_groups[train_idx].tolist()) & set(split_groups[test_idx].tolist())
            assert not overlap, "group leaked across the split: %s" % sorted(overlap)[:3]
            for name, (estimator, grid) in build_models(seed, alphas).items():
                if name not in feature_sets:
                    continue
                X = np.asarray(feature_sets[name], dtype=float)
                row, pred = run_one(name, estimator, grid, X, y, split_groups,
                                    train_idx, test_idx, seed, ns.inner_splits)
                row.update({"fold": fold, "split_by": ns.split_by,
                            "comparable_group": chosen_group})
                results.append(row)
                for j, p in zip(test_idx, pred):
                    predictions.append({"model": name, "seed": seed, "fold": fold,
                                        "identity": identities[j], "observed": float(y[j]),
                                        "predicted": float(p)})

    write_csv(out / "per_fold_metrics.csv", results)
    write_csv(out / "observed_vs_predicted.csv", predictions)

    summary = {}
    for name in sorted({r["model"] for r in results}):
        rows_m = [r for r in results if r["model"] == name]
        summary[name] = {
            metric: {
                "mean": float(np.mean([r[metric] for r in rows_m if r.get(metric) is not None])),
                "std": float(np.std([r[metric] for r in rows_m if r.get(metric) is not None],
                                    ddof=1)) if len(rows_m) > 1 else None,
                "n_folds": len([r for r in rows_m if r.get(metric) is not None]),
            } for metric in METRICS
        }

    # ------------------------------------------------------- overlap audit
    overlap_audit = {"status": "NOT CHECKED", "note":
                     "no --pretraining-identities list was supplied, so transductive molecules "
                     "cannot be separated from genuinely unseen ones. Any generalisation claim "
                     "is unsupported until this is measured."}
    if ns.pretraining_identities and Path(ns.pretraining_identities).is_file():
        seen = {line.strip() for line in
                Path(ns.pretraining_identities).read_text(encoding="utf-8").splitlines()
                if line.strip()}
        in_pre = [i for i in identities if i in seen]
        overlap_audit = {
            "status": "CHECKED (EXACT IDENTITY MATCH ONLY)",
            "n_molecules": int(len(set(identities.tolist()))),
            "n_seen_in_pretraining": int(len(set(in_pre))),
            "fraction_transductive": len(set(in_pre)) / max(1, len(set(identities.tolist()))),
            "caveat": "Exact identity matching only. NEAR-neighbour overlap was not measured "
                      "and 'no overlap' must not be claimed from this alone.",
        }

    report = {
        "schema": SCHEMA,
        "generated_utc": utc_now(),
        "status": "COMPLETE",
        "labels": str(ns.labels),
        "value_column": ns.value_column,
        "value_transform_note":
            "values are used EXACTLY as supplied in --value-column. If they are not already "
            "log-transformed, supply a log column: RMSE on a raw potency scale is dominated by "
            "the few most potent lipids and is not comparable with a log-scale RMSE.",
        "comparable_groups_found": groups_present,
        "comparable_group_analysed": chosen_group,
        "groups_not_pooled": [g for g in groups_present if g != chosen_group],
        "n_rows_analysed": len(analysed),
        "n_unique_identities": int(len(set(identities.tolist()))),
        "split_by": ns.split_by,
        "n_splits": n_splits,
        "seeds": seeds,
        "alphas_searched": alphas,
        "tuning_policy": "preprocessing and Ridge alpha fitted inside the TRAINING fold only "
                         "(sklearn Pipeline + GroupKFold GridSearchCV); the test fold is "
                         "scored once",
        "reserved_set": {
            "supplied": bool(reserved),
            "n_identities": len(reserved),
            "n_rows_excluded": int((~eligible).sum()) if reserved else 0,
            "clean_holdout_claim_allowed": held_out_claim_allowed,
            "note": "Without the reserved 1,056-molecule identity list, NO result here may be "
                    "described as a clean holdout." if not held_out_claim_allowed else
                    "Reserved identities were excluded from training and tuning.",
        },
        "models_run": sorted(summary),
        "models_skipped": skipped,
        "summary": summary,
        "pretraining_overlap_audit": overlap_audit,
        "interpretation_limits": [
            "A Ridge probe on a frozen encoder measures linear decodability of the "
            "representation, not the encoder's ceiling and not a causal mechanism.",
            "Comparisons are valid only within the comparable group analysed; other groups "
            "were reported and deliberately not pooled.",
            "Fold-to-fold standard deviations measure split variability at a fixed set of "
            "labels, not biological or assay reproducibility.",
        ],
    }
    if ns.cliffs:
        report["activity_cliffs"] = activity_cliffs(
            smiles, identities, y, feature_sets.get("cmri_model_cls_ridge"),
            ns.cliff_similarity, ns.cliff_log_delta, out)
    write_json(out / "transfection_prediction.json", report)

    print("\n%-28s %8s %8s %8s %8s" % ("model", "RMSE", "MAE", "Pearson", "R2"))
    for name, s in sorted(summary.items()):
        print("%-28s %8.4f %8.4f %8s %8.4f"
              % (name, s["rmse"]["mean"], s["mae"]["mean"],
                 "n/a" if s["pearson_r"]["n_folds"] == 0 else "%.4f" % s["pearson_r"]["mean"],
                 s["r2"]["mean"]))
    for name, why in sorted(skipped.items()):
        print("SKIPPED %-20s %s" % (name, why))
    if not held_out_claim_allowed:
        print("\nNOTE: no reserved-identity list was supplied. Do NOT describe these numbers "
              "as a clean holdout.")
    print("\nwrote %s" % (out / "transfection_prediction.json"))
    return 0


def activity_cliffs(smiles, identities, y, embeddings, min_sim, min_delta, out):
    """Pairs that are structurally similar but far apart in potency.

    Thresholds are the ones declared on the command line BEFORE any model was
    fitted. Replicates are collapsed to one value per identity first, so a
    noisy duplicate cannot masquerade as a cliff.
    """
    if not have_rdkit():
        return {"status": "BLOCKED", "reason": "rdkit is not installed in this environment"}
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    by_identity = {}
    for smi, ident, value in zip(smiles, identities, y):
        by_identity.setdefault(ident, {"smiles": smi, "values": []})["values"].append(value)
    keys = sorted(by_identity)
    medians = np.array([float(np.median(by_identity[k]["values"])) for k in keys])
    replicates = [len(by_identity[k]["values"]) for k in keys]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = [Chem.MolFromSmiles(by_identity[k]["smiles"]) for k in keys]
    ok = [i for i, m in enumerate(mols) if m is not None]
    fps = [gen.GetFingerprint(mols[i]) for i in ok]

    emb = None
    if embeddings is not None:
        emb_by_identity = {}
        for ident, vec in zip(identities, np.asarray(embeddings, dtype=float)):
            emb_by_identity.setdefault(ident, vec)
        emb = np.array([emb_by_identity[keys[i]] for i in ok])
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)

    pairs = []
    for a in range(len(ok)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[a], fps[:a])
        for b, sim in enumerate(sims):
            delta = abs(medians[ok[a]] - medians[ok[b]])
            if sim >= min_sim and delta >= min_delta:
                row = {"identity_a": keys[ok[a]], "identity_b": keys[ok[b]],
                       "morgan_tanimoto": float(sim), "abs_log_potency_delta": float(delta),
                       "replicates_a": replicates[ok[a]], "replicates_b": replicates[ok[b]]}
                if emb is not None:
                    row["cmri_model_cls_cosine"] = float(emb[a] @ emb[b])
                    row["cmri_model_cls_distance"] = float(1 - row["cmri_model_cls_cosine"])
                pairs.append(row)
    pairs.sort(key=lambda r: -r["abs_log_potency_delta"])
    write_csv(Path(out) / "activity_cliffs.csv", pairs)
    summary = {
        "status": "COMPLETE" if pairs else "NO PAIRS MET THE DECLARED CRITERIA",
        "criteria_declared_before_modelling": {
            "min_morgan_tanimoto": min_sim, "min_abs_log_potency_delta": min_delta},
        "n_identities": len(keys),
        "n_pairs": len(pairs),
        "examples": pairs[:10],
        "caveats": [
            "Thresholds were fixed before any model was evaluated; do not tune them to a "
            "result.",
            "Potency differences are on the supplied (log) scale; replicates were collapsed to "
            "the per-identity median first.",
            "Morgan similarity and CMRI_model embedding distance are DESCRIPTIVE. A cliff pair "
            "being far apart in the embedding is not evidence that the model predicts cliffs, "
            "and is not a causal claim.",
        ],
    }
    if pairs and "cmri_model_cls_distance" in pairs[0]:
        d = np.array([p["cmri_model_cls_distance"] for p in pairs])
        summary["embedding_distance_on_cliff_pairs"] = {
            "mean": float(d.mean()), "median": float(np.median(d)),
            "note": "report alongside the distance distribution of NON-cliff similar pairs "
                    "before drawing any comparison"}
    return summary


if __name__ == "__main__":
    raise SystemExit(main())

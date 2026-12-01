"""Shared fixtures for the CMRI_model validation-script tests.

Everything here is LOCAL SYNTHETIC data written into a pytest temp directory.
The real 10K evaluation folders on the HPC are never read, written or needed,
and nothing here is evidence that an HPC evaluation ran.

`make_eval_dir` builds a folder with exactly the schema the historical
batch-8 evaluator wrote (see `validation/notebooks/general/
HEART_H200_One_Notebook_Project_Results.ipynb`, cell 17):

    evaluation_summary.json       status/counts/hashes/checkpoint_args
    objective_batches.csv         one row per batch of 8, with the recorded
                                  unweighted NT-Xent in `contrastive_loss`
    molecule_diagnostics.csv      2N rows, view-0 block then view-1 block
    atom_token_class_accuracy.csv per-token masked-target counts
    cls_view0/1.npy               raw CLS, (N, d)
    projected_view0/1.npy         L2-normalised projector output, (N, d)

The recorded `contrastive_loss` is computed with the NumPy reference, so a
fixture is self-consistent and the reproduction step must agree with it.
"""
import csv
import hashlib
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from cmri_ntxent import cross_view_retrieval, ntxent_group  # noqa: E402

BATCH_FIELDS = ["start", "n_molecules", "n_views", "masked_token_cnt", "masked_token_hit",
                "masked_acc", "masked_token_loss", "masked_coord_loss", "masked_dist_loss",
                "contrastive_loss", "official_weighted_loss", "coord_pred_rmse",
                "coord_noisy_rmse", "coord_denoising_improvement",
                "distance_pred_rmse_original_units", "positive_projection_cosine",
                "negative_projection_cosine", "contrastive_top1_view0_to_view1",
                "contrastive_top1_view1_to_view0", "augmentation_token_mismatch_fraction"]
MOL_FIELDS = ["sample_order", "lmdb_index", "view", "masked_atom_count", "masked_atom_hits",
              "masked_atom_accuracy", "coord_pred_rmse", "coord_noisy_rmse"]
ATOM_FIELDS = ["token_id", "token_symbol", "masked_targets", "correct", "accuracy",
               "target_fraction"]

# A plausible masked-atom target distribution: carbon dominates, some rare
# elements, one zero-support class, plus a dictionary special token.
DEFAULT_ELEMENTS = [
    # token_id, symbol, masked_targets, correct
    (4, "C", 60000, 59400),
    (5, "O", 12000, 11640),
    (6, "N", 9000, 8550),
    (7, "S", 1200, 1056),
    (8, "F", 800, 664),
    (9, "Cl", 600, 468),
    (10, "Br", 120, 78),          # below the 500 support cut
    (11, "I", 40, 18),            # below every cut except 20
    (12, "P", 15, 3),             # below 20 as well
    (13, "Si", 0, 0),             # zero support -> must be "unavailable"
    (3, "[MASK]", 50, 50),        # special token -> excluded from element means
]


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in fields})


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_atom_csv(path, elements=None, scale=1.0):
    elements = elements or DEFAULT_ELEMENTS
    rows = []
    total = sum(int(n * scale) for _, _, n, _ in elements)
    for token_id, symbol, n, correct in elements:
        n = int(n * scale)
        correct = min(int(correct * scale), n)
        rows.append({"token_id": token_id, "token_symbol": symbol, "masked_targets": n,
                     "correct": correct,
                     "accuracy": (correct / n) if n else "",
                     "target_fraction": (n / total) if total else ""})
    write_csv(path, rows, ATOM_FIELDS)
    return rows, total


@pytest.fixture
def make_eval_dir(tmp_path):
    """Factory: make_eval_dir(name, n=2000, dim=32, batch=8, **kwargs) -> Path."""

    def build(name, *, n=2000, dim=32, batch=8, seed=0, elements=None, atom_scale=1.0,
              status="complete", corrupt=None, checkpoint_name="checkpoint_best.pt",
              manifest_rows=None, drop=()):
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)

        base = rng.normal(size=(n, dim))
        base /= np.linalg.norm(base, axis=1, keepdims=True)
        z1 = base + 0.05 * rng.normal(size=(n, dim))
        z1 /= np.linalg.norm(z1, axis=1, keepdims=True)
        cls0 = rng.normal(size=(n, dim)) * 22.0
        cls1 = cls0 + rng.normal(size=(n, dim)) * 0.1

        np.save(d / "cls_view0.npy", cls0.astype(np.float32))
        np.save(d / "cls_view1.npy", cls1.astype(np.float32))

        # The per-batch table is computed from the CLEAN arrays first, so a
        # fixture is internally consistent, and `corrupt` then damages only
        # what is written to disk. That is the real failure mode the evaluator
        # has to catch: stored arrays that no longer describe the recorded
        # forward pass.
        rows = []
        for start in range(0, n, batch):
            stop = min(start + batch, n)
            size = stop - start
            if size < 2:
                continue
            out = ntxent_group(base[start:stop], z1[start:stop])
            ret = cross_view_retrieval(base[start:stop], z1[start:stop])
            rows.append({
                "start": start, "n_molecules": size, "n_views": 2 * size,
                "masked_token_cnt": 40 * size, "masked_token_hit": 39 * size,
                "masked_acc": 39 / 40,
                "masked_token_loss": 0.035, "masked_coord_loss": 0.0094,
                "masked_dist_loss": 0.0018,
                "contrastive_loss": out["loss"],
                "official_weighted_loss": 0.1139,
                "coord_pred_rmse": 0.138, "coord_noisy_rmse": 0.566,
                "coord_denoising_improvement": 0.428,
                "distance_pred_rmse_original_units": 0.2028,
                "positive_projection_cosine": out["positive_cosine_mean"],
                "negative_projection_cosine": out["cross_view_offdiag_cosine_mean"],
                "contrastive_top1_view0_to_view1": ret["top1_view0_to_view1"],
                "contrastive_top1_view1_to_view0": ret["top1_view1_to_view0"],
                "augmentation_token_mismatch_fraction": 0.11,
            })
        write_csv(d / "objective_batches.csv", rows, BATCH_FIELDS)

        if corrupt == "nan":
            base[7, 0] = np.nan
        elif corrupt == "zero":
            base[11] = 0.0
        elif corrupt == "short":
            z1 = z1[: n - 5]
        np.save(d / "projected_view0.npy", base.astype(np.float32))
        np.save(d / "projected_view1.npy", z1.astype(np.float32))

        mol = []
        for view in (0, 1):
            for i in range(n):
                mol.append({"sample_order": i, "lmdb_index": 1000 + i, "view": view,
                            "masked_atom_count": 40, "masked_atom_hits": 39,
                            "masked_atom_accuracy": 39 / 40,
                            "coord_pred_rmse": 0.13, "coord_noisy_rmse": 0.56})
        write_csv(d / "molecule_diagnostics.csv", mol, MOL_FIELDS)

        atom_rows, atom_total = make_atom_csv(d / "atom_token_class_accuracy.csv",
                                              elements=elements, scale=atom_scale)
        correct_total = sum(r["correct"] for r in atom_rows)

        manifest = d / "sample_metadata.csv"
        write_csv(manifest,
                  manifest_rows or [{"sample_order": i, "lmdb_index": 1000 + i,
                                     "lmdb_key": str(1000 + i),
                                     "smiles": "C" * (1 + i % 7),
                                     "canonical_smiles": "C" * (1 + i % 7)}
                                    for i in range(n)],
                  ["sample_order", "lmdb_index", "lmdb_key", "smiles", "canonical_smiles"])
        checkpoint = d / checkpoint_name
        checkpoint.write_bytes(b"synthetic-checkpoint-for-tests")

        summary = {
            "status": status,
            "utc": "2026-11-30T00:00:00+00:00",
            "variant": "trained",
            "n_molecules": n,
            "n_views": 2 * n,
            "batches": len(rows),
            "batch_size_molecules": batch,
            "masked_tokens": atom_total,
            "masked_token_hits": correct_total,
            "masked_atom_accuracy": correct_total / atom_total if atom_total else None,
            "masked_atom_majority_class_baseline_accuracy":
                max(r["masked_targets"] for r in atom_rows) / atom_total if atom_total else None,
            "masked_atom_majority_class_token_id": 4,
            "coord_pred_rmse": 0.138, "coord_noisy_rmse": 0.566,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "manifest": str(manifest),
            "manifest_sha256": sha256_file(manifest),
            "source_lmdb": str(d / "valid.lmdb"),
            "checkpoint_args": {"task": "unimol_contrastive", "loss": "unimol_contrastive",
                                "arch": "unimol_contrastive_base", "encoder_embed_dim": dim,
                                "encoder_layers": 15, "encoder_attention_heads": 64,
                                "contrastive_view_mode": "independent", "mask_prob": 0.15,
                                "contrastive_loss": 10.0, "masked_token_loss": 1.0,
                                "masked_coord_loss": 5.0, "masked_dist_loss": 10.0},
            "criterion_mean_over_batches": {
                "contrastive_loss": float(np.mean([r["contrastive_loss"] for r in rows])),
                "masked_token_loss": 0.035,
            },
        }
        with open(d / "evaluation_summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, sort_keys=True)

        for name_to_drop in drop:
            (d / name_to_drop).unlink()
        return d

    return build

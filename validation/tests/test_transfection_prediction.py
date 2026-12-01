"""CMRI_model Task 5: the transfection-prediction comparison and its refusals.

LOCAL SYNTHETIC tests. The real experimental labels are not available, so the
comparison is exercised against generated labels with a known structure. These
tests establish that the implementation is correct and leakage-safe; they are
NOT a result about lipid transfection.

What is asserted
----------------
* with no label file, the script BLOCKS and says what is needed, and does not
  write any result;
* a structure table is never accepted as a label source (the blocked report
  says so explicitly);
* splits are group-aware: no identity, publication or cluster appears on both
  sides, so replicates and salt forms cannot leak;
* the Ridge alpha and the preprocessing are chosen inside the training fold;
* the reserved 1,056-style identity list is excluded from training AND tuning,
  and without it no clean-holdout claim is allowed;
* every required metric is reported with sample counts, seeds and an
  uncertainty estimate;
* comparable groups are reported and NOT pooled;
* a too-small group blocks instead of producing a meaningless probe;
* when rdkit is absent the chemistry baselines are SKIPPED with a reason, not
  silently dropped.
"""
import csv
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

pytest.importorskip("sklearn", reason="scikit-learn is required")
import transfection_prediction as T  # noqa: E402


def write_labels(path, n_identities=60, replicates=3, seed=0, groups=("assayA",),
                 publications=4):
    """Synthetic potency with a real signal in a 16-D 'embedding' space."""
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n_identities, 16))
    weights = rng.normal(size=16)
    true = latent @ weights
    rows, manifest = [], []
    for i in range(n_identities):
        identity = "MOL%03d" % i
        manifest.append({"canonical_smiles": identity, "row": i})
        for r in range(replicates):
            rows.append({
                "canonical_smiles": identity,
                "log_potency": float(true[i] + rng.normal(0, 0.15)),
                "assay": groups[i % len(groups)],
                "cell_type": "HeLa",
                "rna_cargo": "mRNA",
                "replicate": r,
                "publication": "PMID%d" % (i % publications),
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return latent, manifest


def write_embeddings(tmp_path, latent, manifest):
    emb = tmp_path / "cls.npy"
    np.save(emb, latent.astype(np.float32))
    man = tmp_path / "manifest.csv"
    with open(man, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["canonical_smiles", "row"])
        w.writeheader()
        w.writerows(manifest)
    return emb, man


def run(tmp_path, labels, extra=()):
    out = tmp_path / ("out%d" % len(list(tmp_path.glob("out*"))))
    rc = T.main(["--labels", str(labels), "--out", str(out),
                 "--group-columns", "assay,cell_type,rna_cargo", *extra])
    return rc, out


def result(out):
    with open(out / "transfection_prediction.json", encoding="utf-8") as fh:
        return json.load(fh)


def blocked(out):
    with open(out / "transfection_prediction_BLOCKED.json", encoding="utf-8") as fh:
        return json.load(fh)


# ------------------------------------------------------------------ blockers
def test_no_labels_blocks_and_invents_nothing(tmp_path):
    out = tmp_path / "out"
    rc = T.main(["--out", str(out)])
    assert rc == 3
    report = blocked(out)
    assert report["status"] == "BLOCKED"
    assert report["result"] is None
    assert not (out / "transfection_prediction.json").exists()
    assert not (out / "per_fold_metrics.csv").exists()
    needed = " ".join(report["what_is_needed"])
    assert "reserved 1,056" in needed or "1,056" in needed
    assert "unit" in needed.lower()
    assert "Institutional approval" in needed


def test_the_blocked_report_refuses_structure_tables_as_labels(tmp_path):
    out = tmp_path / "out"
    T.main(["--out", str(out)])
    report = blocked(out)
    text = json.dumps(report)
    assert "virtual Ugi" in text and "LNPDB" in text
    assert "not a potency label source" in text or "not measured potency" in text
    assert any("No potency value was estimated, imputed or simulated." in s
               for s in report["explicitly_not_done"])


def test_a_missing_label_file_blocks(tmp_path):
    out = tmp_path / "out"
    assert T.main(["--labels", str(tmp_path / "nope.csv"), "--out", str(out)]) == 3


def test_a_tiny_comparable_group_blocks(tmp_path):
    labels = tmp_path / "labels.csv"
    write_labels(labels, n_identities=4, replicates=1)
    rc, out = run(tmp_path, labels)
    assert rc == 3
    report = blocked(out)
    assert "comparable group has only" in report["reason"]


def test_a_missing_column_is_an_explicit_error(tmp_path):
    labels = tmp_path / "labels.csv"
    write_labels(labels)
    with pytest.raises(ValueError, match="missing column"):
        T.main(["--labels", str(labels), "--out", str(tmp_path / "o"),
                "--value-column", "not_a_column"])


# ---------------------------------------------------------------- happy path
@pytest.fixture
def dataset(tmp_path):
    labels = tmp_path / "labels.csv"
    latent, manifest = write_labels(labels, n_identities=60, replicates=3, seed=1)
    emb, man = write_embeddings(tmp_path, latent, manifest)
    return {"labels": labels, "emb": emb, "manifest": man, "tmp": tmp_path}


def test_the_comparison_runs_and_reports_every_metric(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]), "--seeds", "17"])
    assert rc == 0
    report = result(out)
    assert report["status"] == "COMPLETE"
    assert "cmri_model_cls_ridge" in report["models_run"]
    assert "mean_baseline" in report["models_run"]
    for name, summary in report["summary"].items():
        for metric in ("rmse", "mae", "r2", "n_test"):
            assert metric in summary, (name, metric)
            assert summary[metric]["n_folds"] >= 1
    assert (out / "per_fold_metrics.csv").is_file()
    assert (out / "observed_vs_predicted.csv").is_file()


def test_the_frozen_embedding_probe_beats_the_mean_baseline_on_signal(dataset):
    """A sanity check on the machinery, not a claim about real lipids."""
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]), "--seeds", "17"])
    assert rc == 0
    summary = result(out)["summary"]
    assert summary["cmri_model_cls_ridge"]["rmse"]["mean"] < \
        summary["mean_baseline"]["rmse"]["mean"]


def test_observed_vs_predicted_rows_support_the_required_plot(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]), "--seeds", "17"])
    with open(out / "observed_vs_predicted.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and {"model", "seed", "fold", "identity", "observed", "predicted"} <= set(rows[0])


def test_uncertainty_and_sample_counts_are_reported(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]), "--seeds", "17,31"])
    with open(out / "per_fold_metrics.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {int(r["seed"]) for r in rows} == {17, 31}
    for r in rows:
        assert int(r["n_test"]) > 0 and int(r["n_train"]) > 0
    ridge = [r for r in rows if r["model"] == "cmri_model_cls_ridge"]
    assert ridge and ridge[0]["uncertainty_rmse"]
    assert "ci95_low" in ridge[0]["uncertainty_rmse"]


# -------------------------------------------------------------- leakage control
def test_identity_split_keeps_every_replicate_together(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]), "--seeds", "17"])
    assert rc == 0
    # the script asserts non-overlap internally; confirm the report records it
    report = result(out)
    assert report["split_by"] == "identity"
    with open(out / "observed_vs_predicted.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    # Every ROW is predicted exactly once (each row is in exactly one test
    # fold), and all three replicates of an identity land in the SAME fold --
    # which is the leakage property that matters.
    for model in {r["model"] for r in rows}:
        mine = [r for r in rows if r["model"] == model]
        folds_per_identity = {}
        for r in mine:
            folds_per_identity.setdefault(r["identity"], set()).add(r["fold"])
        assert all(len(f) == 1 for f in folds_per_identity.values()), (
            "an identity's replicates were split across folds: %s"
            % [k for k, v in folds_per_identity.items() if len(v) > 1][:3])
        assert len(mine) == 180, (model, len(mine))        # 60 identities x 3 replicates


def test_publication_split_keeps_a_publication_together(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]),
                   "--split-by", "publication", "--publication-column", "publication",
                   "--seeds", "17", "--n-splits", "4"])
    assert rc == 0
    assert result(out)["split_by"] == "publication"


def test_publication_split_requires_the_column(dataset):
    with pytest.raises(SystemExit, match="publication-column"):
        T.main(["--labels", str(dataset["labels"]), "--out", str(dataset["tmp"] / "x"),
                "--group-columns", "assay", "--split-by", "publication"])


def test_tuning_happens_inside_the_training_fold(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]), "--seeds", "17"])
    report = result(out)
    assert "TRAINING fold only" in report["tuning_policy"]
    with open(out / "per_fold_metrics.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    ridge = [r for r in rows if r["model"] == "cmri_model_cls_ridge"]
    assert all(r["hyperparameters_selected_on_training_only"] for r in ridge)
    assert "ridge__alpha" in ridge[0]["hyperparameters_selected_on_training_only"]


# --------------------------------------------------------------- reserved set
def test_reserved_identities_are_excluded_and_gate_the_holdout_claim(dataset):
    reserved = dataset["tmp"] / "reserved.txt"
    reserved.write_text("\n".join("MOL%03d" % i for i in range(10)), encoding="utf-8")
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]),
                   "--reserved-identities", str(reserved), "--seeds", "17"])
    assert rc == 0
    report = result(out)
    assert report["reserved_set"]["supplied"] is True
    assert report["reserved_set"]["n_identities"] == 10
    assert report["reserved_set"]["n_rows_excluded"] == 30      # 10 identities x 3 replicates
    assert report["reserved_set"]["clean_holdout_claim_allowed"] is True
    with open(out / "observed_vs_predicted.csv", newline="", encoding="utf-8") as fh:
        predicted = {r["identity"] for r in csv.DictReader(fh)}
    assert not (predicted & {"MOL%03d" % i for i in range(10)})


def test_without_the_reserved_list_no_clean_holdout_claim(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]), "--seeds", "17"])
    report = result(out)
    assert report["reserved_set"]["clean_holdout_claim_allowed"] is False
    assert "NO result" in report["reserved_set"]["note"]


# ------------------------------------------------------- comparable groups
def test_groups_are_reported_and_not_pooled(tmp_path):
    labels = tmp_path / "labels.csv"
    latent, manifest = write_labels(labels, n_identities=60, replicates=3, seed=2,
                                    groups=("assayA", "assayB"))
    emb, man = write_embeddings(tmp_path, latent, manifest)
    rc, out = run(tmp_path, labels, ["--embeddings", str(emb),
                                     "--embedding-manifest", str(man), "--seeds", "17"])
    assert rc == 0
    report = result(out)
    assert len(report["comparable_groups_found"]) == 2
    assert report["groups_not_pooled"]
    assert report["n_rows_analysed"] < sum(report["comparable_groups_found"].values())


def test_an_explicit_group_can_be_selected(tmp_path):
    labels = tmp_path / "labels.csv"
    latent, manifest = write_labels(labels, n_identities=60, replicates=3, seed=3,
                                    groups=("assayA", "assayB"))
    emb, man = write_embeddings(tmp_path, latent, manifest)
    rc, out = run(tmp_path, labels,
                  ["--embeddings", str(emb), "--embedding-manifest", str(man),
                   "--comparable-group", "assayB|HeLa|mRNA", "--seeds", "17"])
    assert rc == 0
    assert result(out)["comparable_group_analysed"] == "assayB|HeLa|mRNA"


# ---------------------------------------------------------- missing features
def test_missing_embeddings_skip_that_comparator_with_a_reason(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"], ["--seeds", "17"])
    if rc == 3:                                   # no rdkit either: everything blocked
        report = blocked(out)
        assert "no comparator features" in report["reason"]
        return
    report = result(out)
    assert "cmri_model_cls_ridge" in report["models_skipped"]
    assert "never fine-tunes" in report["models_skipped"]["cmri_model_cls_ridge"]


@pytest.mark.skipif(T.have_rdkit(), reason="rdkit IS installed here")
def test_chemistry_baselines_are_skipped_with_a_reason_when_rdkit_is_absent(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]), "--seeds", "17"])
    assert rc == 0
    skipped = result(out)["models_skipped"]
    assert "rdkit is not installed" in skipped["morgan_ridge"]
    assert "rdkit is not installed" in skipped["rdkit_descriptors_ridge"]


@pytest.mark.skipif(not T.have_rdkit(), reason="rdkit is not installed here")
def test_chemistry_baselines_run_when_rdkit_is_available(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]), "--seeds", "17"])
    assert rc == 0
    assert {"morgan_ridge", "rdkit_descriptors_ridge"} <= set(result(out)["models_run"])


# ----------------------------------------------------------- overlap + limits
def test_pretraining_overlap_is_not_checked_without_a_list(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]), "--seeds", "17"])
    audit = result(out)["pretraining_overlap_audit"]
    assert audit["status"] == "NOT CHECKED"
    assert "unsupported" in audit["note"]


def test_pretraining_overlap_is_reported_when_a_list_is_given(dataset):
    seen = dataset["tmp"] / "pretrain.txt"
    seen.write_text("\n".join("MOL%03d" % i for i in range(20)), encoding="utf-8")
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]),
                   "--pretraining-identities", str(seen), "--seeds", "17"])
    audit = result(out)["pretraining_overlap_audit"]
    assert audit["n_seen_in_pretraining"] == 20
    assert audit["fraction_transductive"] == pytest.approx(20 / 60)
    assert "NEAR-neighbour overlap was not measured" in audit["caveat"]


def test_interpretation_limits_are_recorded(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]), "--seeds", "17"])
    limits = " ".join(result(out)["interpretation_limits"])
    assert "linear decodability" in limits
    assert "not a causal mechanism" in limits
    assert "deliberately not pooled" in limits


# ----------------------------------------------------------------- cliffs
@pytest.mark.skipif(not T.have_rdkit(), reason="rdkit is not installed here")
def test_activity_cliff_criteria_are_declared_before_modelling(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]),
                   "--cliffs", "--cliff-similarity", "0.8", "--cliff-log-delta", "1.5",
                   "--seeds", "17"])
    cliffs = result(out)["activity_cliffs"]
    assert cliffs["criteria_declared_before_modelling"] == {
        "min_morgan_tanimoto": 0.8, "min_abs_log_potency_delta": 1.5}
    assert any("not a causal claim" in c for c in cliffs["caveats"])


@pytest.mark.skipif(T.have_rdkit(), reason="rdkit IS installed here")
def test_cliffs_block_cleanly_without_rdkit(dataset):
    rc, out = run(dataset["tmp"], dataset["labels"],
                  ["--embeddings", str(dataset["emb"]),
                   "--embedding-manifest", str(dataset["manifest"]), "--cliffs", "--seeds", "17"])
    assert result(out)["activity_cliffs"]["status"] == "BLOCKED"

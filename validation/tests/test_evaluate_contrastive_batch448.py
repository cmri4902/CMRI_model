"""CMRI_model Task 3: the batch-448 frozen regrouped evaluation, end to end.

LOCAL SYNTHETIC tests against fixture evaluation folders in the exact schema
the historical batch-8 evaluator wrote. They establish the provenance checks,
the reproduction step, the grouping and the refusals. They are NOT a result
about the real 10K splits.

What is asserted
----------------
* a complete folder passes inventory, and the recorded batch-8 NT-Xent is
  reproduced from the stored arrays within tolerance;
* group-448 produces 22 full groups and a SEPARATE 144 remainder at n=10,000,
  and the remainder is never folded into the primary mean;
* the group-8 and group-448 numbers are reported side by side with an explicit
  note that the difference is the negative count;
* retrieval (448 candidates) is reported separately from NT-Xent (894
  negatives), and both negative definitions appear;
* input folders are never modified;
* a missing, truncated, NaN or zero-norm array BLOCKS the split and emits an
  inference-only recovery command instead of a number;
* a changed checkpoint/manifest hash blocks unless explicitly allowed;
* unpaired molecule_diagnostics rows, a gapped batch table and a wrong
  embedding dimension are all caught;
* the regrouping sensitivity analysis is separately labelled;
* an existing output folder is not overwritten without --force.
"""
import csv
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import evaluate_contrastive_batch448 as E  # noqa: E402
from conftest import BATCH_FIELDS, MOL_FIELDS, write_csv  # noqa: E402


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def tree_digest(root):
    """Digest of (relative path, size, bytes) for every file, to prove read-only."""
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            p = os.path.join(dirpath, name)
            h.update(os.path.relpath(p, root).replace(os.sep, "/").encode())
            with open(p, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


def run(args):
    return E.main(args)


# ------------------------------------------------------------------- happy path
def test_complete_folder_reproduces_batch8_and_produces_group_448(tmp_path, make_eval_dir):
    d = make_eval_dir("full_10k_batch8", n=10_000, dim=16, seed=21)
    out = tmp_path / "out"
    before = tree_digest(d)
    rc = run(["--eval-dir", "validation=%s" % d, "--out", str(out),
              "--group-size", "448", "--model-label", "CMRI_model-General"])
    assert rc == 0
    assert tree_digest(d) == before, "the input evaluation folder was modified"

    report = read_json(out / "CMRI_model-General" / "completion_report.json")
    entry = report["splits"]["validation"]
    assert entry["status"] == "COMPLETE"
    assert entry["batch8_reproduction"]["batch8_reproduced"] is True
    assert entry["batch8_reproduction"]["loss_abs_diff_max"] < 1e-6
    assert entry["batch8_reproduction"]["top1_direction_mismatches"] == 0

    g = entry["group_448"]
    assert g["n_full_groups"] == 22
    assert g["n_records_in_full_groups"] == 9856
    assert g["remainder"]["n_molecules"] == 144
    assert g["negatives_per_anchor"] == 894
    assert g["retrieval_candidates_per_query"] == 448
    assert "must NOT be averaged" in g["remainder"]["note"]
    # the remainder is genuinely excluded from the primary mean
    rows = list(csv.DictReader(open(out / "CMRI_model-General" / "validation"
                                    / "groups_448.csv", newline="", encoding="utf-8")))
    full = [float(r["ntxent_loss"]) for r in rows if r["group_kind"] == "full_group_448"]
    rest = [float(r["ntxent_loss"]) for r in rows if r["group_kind"] == "remainder"]
    assert len(full) == 22 and len(rest) == 1
    assert g["primary_ntxent_loss_mean_over_full_groups"] == pytest.approx(float(np.mean(full)))
    assert g["primary_ntxent_loss_mean_over_full_groups"] != pytest.approx(
        float(np.mean(full + rest)))
    # a smaller group has fewer negatives, so its loss is lower
    assert rest[0] < min(full)


def test_group_size_effect_is_reported_explicitly(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=4480, dim=16, seed=22)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 0
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    eff = entry["group_size_effect"]
    assert eff["group_8_mean_ntxent"] < eff["group_448_mean_ntxent"]
    assert "negatives" in eff["note"] and "not a change in the model" in eff["note"]
    assert entry["group_8_recomputed"]["negatives_per_anchor"] == 14
    assert entry["group_448"]["negatives_per_anchor"] == 894


def test_both_negative_definitions_and_the_false_negative_caveat_are_recorded(
        tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=23)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 0
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    defs = entry["negative_definitions"]
    assert "2B-2" in defs["ntxent_negative_cosine_*"]
    assert "negative_projection_cosine" in defs["cross_view_offdiag_cosine_*"]
    assert "false negative" in defs["false_negative_caveat"].lower()
    rows = list(csv.DictReader(open(out / "CMRI_model-General" / "v" / "groups_448.csv",
                                    newline="", encoding="utf-8")))
    row = rows[0]
    assert float(row["ntxent_negative_cosine_mean"]) != float(
        row["cross_view_offdiag_cosine_mean"])
    assert row["retrieval_top1_view0_to_view1"] and row["retrieval_top5_view0_to_view1"]
    assert float(row["retrieval_chance_top1"]) == pytest.approx(1 / 448)


def test_labels_say_frozen_regrouped_evaluation(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=24)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 0
    report = read_json(out / "CMRI_model-General" / "completion_report.json")
    assert "FROZEN REGROUPED EVALUATION" in report["evaluation_kind"]
    note = report["not_a_training_trajectory"]
    assert "not the historical training loss curve" in note
    assert "epoch-shuffled" in note


def test_two_splits_are_both_processed(tmp_path, make_eval_dir):
    a = make_eval_dir("train_10k_batch8", n=896, dim=16, seed=25)
    b = make_eval_dir("full_10k_batch8", n=896, dim=16, seed=26)
    out = tmp_path / "out"
    assert run(["--eval-dir", "train=%s" % a, "--eval-dir", "validation=%s" % b,
                "--out", str(out)]) == 0
    report = read_json(out / "CMRI_model-General" / "completion_report.json")
    assert report["completion"]["splits_complete"] == ["train", "validation"]
    assert report["completion"]["splits_blocked"] == []


def test_inventory_only_stops_before_computing(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=27)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out), "--inventory-only"]) == 0
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    assert entry["status"] == "INVENTORY_ONLY"
    assert "group_448" not in entry
    assert not (out / "CMRI_model-General" / "v" / "groups_448.csv").exists()


def test_regrouping_sensitivity_is_separately_labelled(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=1792, dim=16, seed=28)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out),
                "--regroup-seeds", "11,12"]) == 0
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    sens = entry["regrouping_sensitivity_SECONDARY"]
    assert "SECONDARY" in sens["label"] and "not the primary result" in sens["label"]
    assert [r["seed"] for r in sens["runs"]] == [11, 12]
    assert all(r["ntxent_loss_mean_over_full_groups"] is not None for r in sens["runs"])


def test_identity_aware_diagnostic_is_opt_in_and_labelled(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=29)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out),
                "--identity-column", "canonical_smiles"]) == 0
    rows = list(csv.DictReader(open(out / "CMRI_model-General" / "v" / "groups_448.csv",
                                    newline="", encoding="utf-8")))
    assert rows[0]["identity_aware_ntxent_loss_DIAGNOSTIC"]
    # without the flag the column stays empty
    out2 = tmp_path / "out2"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out2)]) == 0
    rows2 = list(csv.DictReader(open(out2 / "CMRI_model-General" / "v" / "groups_448.csv",
                                     newline="", encoding="utf-8")))
    assert rows2[0]["identity_aware_ntxent_loss_DIAGNOSTIC"] == ""


# -------------------------------------------------------------------- refusals
@pytest.mark.parametrize("dropped", ["projected_view0.npy", "projected_view1.npy",
                                     "objective_batches.csv", "evaluation_summary.json",
                                     "atom_token_class_accuracy.csv"])
def test_a_missing_required_file_blocks_the_split(tmp_path, make_eval_dir, dropped):
    d = make_eval_dir("full", n=896, dim=16, seed=30, drop=(dropped,))
    out = tmp_path / "out"
    rc = run(["--eval-dir", "v=%s" % d, "--out", str(out)])
    assert rc == 2
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    assert entry["status"] == "BLOCKED"
    assert any(dropped in p for p in entry["blocker"])


def test_a_blocked_split_emits_an_inference_only_recovery_command(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=31, drop=("projected_view1.npy",))
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 2
    rec = read_json(out / "CMRI_model-General" / "v" / "inventory.json")["recovery"]
    text = "\n".join(rec["command"])
    assert "batch_size=8" in text                     # the historical inference batch size
    assert "recovered_" in text                       # writes to a NEW directory
    assert "Nothing is submitted automatically" in rec["note"]
    assert "never overwritten" in rec["note"]


@pytest.mark.parametrize("corrupt, needle", [("nan", "non-finite"), ("zero", "zero row")])
def test_corrupted_arrays_block_rather_than_produce_a_number(tmp_path, make_eval_dir,
                                                             corrupt, needle):
    d = make_eval_dir("full", n=896, dim=16, seed=32, corrupt=corrupt)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 2
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    assert entry["status"] == "BLOCKED"
    assert any(needle in p for p in entry["blocker"]), entry["blocker"]


def test_a_truncated_array_blocks(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=33, corrupt="short")
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 2
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    assert any("row counts disagree" in p for p in entry["blocker"]), entry["blocker"]


def test_an_unreadable_npy_blocks(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=34)
    (d / "projected_view0.npy").write_bytes(b"not a numpy file at all")
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 2
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    assert any("cannot be read as .npy" in p for p in entry["blocker"]), entry["blocker"]


def test_an_incomplete_status_blocks(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=35, status="failed")
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 2
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    assert any("not 'complete'" in p for p in entry["blocker"])


def test_a_changed_checkpoint_hash_blocks_unless_allowed(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=36)
    (d / "checkpoint_best.pt").write_bytes(b"a different checkpoint entirely")
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 2
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    assert any("sha256 changed" in p for p in entry["blocker"])
    out2 = tmp_path / "out2"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out2), "--allow-changed-hashes"]) == 0
    inv = read_json(out2 / "CMRI_model-General" / "v" / "inventory.json")
    assert any("sha256 changed" in w for w in inv["warnings"])


def test_unpaired_molecule_diagnostics_are_caught(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=37)
    rows = list(csv.DictReader(open(d / "molecule_diagnostics.csv", newline="",
                                    encoding="utf-8")))
    rows[900]["sample_order"] = 999999            # a view-1 row now out of order
    write_csv(d / "molecule_diagnostics.csv", rows, MOL_FIELDS)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 2
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    assert any("not paired" in p for p in entry["blocker"]), entry["blocker"]


def test_a_gapped_batch_table_is_caught(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=38)
    rows = list(csv.DictReader(open(d / "objective_batches.csv", newline="", encoding="utf-8")))
    del rows[5]
    write_csv(d / "objective_batches.csv", rows, BATCH_FIELDS)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 2
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    assert any("gap/overlap" in p or "covers" in p for p in entry["blocker"]), entry["blocker"]


def test_a_wrong_embedding_dimension_is_caught(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=39)
    summary = read_json(d / "evaluation_summary.json")
    summary["checkpoint_args"]["encoder_embed_dim"] = 512
    with open(d / "evaluation_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 2
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    assert any("embedding dim" in p for p in entry["blocker"]), entry["blocker"]


def test_expect_records_refuses_the_wrong_split_size(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=40)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out),
                "--expect-records", "10000"]) == 2
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    assert any("expected 10000 records" in p for p in entry["blocker"])


def test_a_failed_batch8_reproduction_is_flagged_not_hidden(tmp_path, make_eval_dir):
    """If the arrays and the recorded losses disagree, say so loudly."""
    d = make_eval_dir("full", n=896, dim=16, seed=41)
    rows = list(csv.DictReader(open(d / "objective_batches.csv", newline="", encoding="utf-8")))
    for r in rows:
        r["contrastive_loss"] = str(float(r["contrastive_loss"]) + 0.5)
    write_csv(d / "objective_batches.csv", rows, BATCH_FIELDS)
    out = tmp_path / "out"
    rc = run(["--eval-dir", "v=%s" % d, "--out", str(out)])
    assert rc == 1
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    assert entry["batch8_reproduction"]["batch8_reproduced"] is False
    assert entry["batch8_reproduction"]["loss_abs_diff_max"] > 0.4
    assert "do not trust" in entry["batch8_reproduction"]["interpretation"].lower()
    # the group-448 numbers are still written, but the flag travels with them
    assert entry["group_448"]["primary_ntxent_loss_mean_over_full_groups"] is not None


def test_existing_output_is_not_overwritten_without_force(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=42)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 0
    with pytest.raises(SystemExit, match="force"):
        run(["--eval-dir", "v=%s" % d, "--out", str(out)])
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out), "--force"]) == 0


def test_a_bad_eval_dir_spec_is_refused(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=43)
    with pytest.raises(SystemExit, match="LABEL=PATH"):
        run(["--eval-dir", str(d), "--out", str(tmp_path / "o")])


def test_a_nonexistent_directory_is_blocked_with_a_recovery_command(tmp_path):
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % (tmp_path / "nope"), "--out", str(out)]) == 2
    inv = read_json(out / "CMRI_model-General" / "v" / "inventory.json")
    assert "does not exist" in " ".join(inv["problems"])
    assert "recovery" in inv


# ---------------------------------------------------------------- provenance
def test_provenance_and_environment_are_recorded(tmp_path, make_eval_dir):
    d = make_eval_dir("full", n=896, dim=16, seed=44)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 0
    report = read_json(out / "CMRI_model-General" / "completion_report.json")
    env = report["environment"]
    assert env["numpy"] and env["python"] and len(env["script_sha256"]) == 64
    inv = read_json(out / "CMRI_model-General" / "v" / "inventory.json")
    assert inv["recorded"]["checkpoint_sha256"]
    assert inv["recorded"]["manifest_sha256"]
    assert inv["recorded"]["checkpoint_args"]["task"] == "unimol_contrastive"
    assert inv["array_health"]["projected_view0"]["unit_norm_within_1e-3"] is True
    assert report["temperature"] == 0.1


def test_duplicate_embedding_rows_are_reported_as_false_negatives(tmp_path, make_eval_dir):
    """Duplicated rows are counted and named, not silently averaged over.

    Editing an array after the recorded batch table was written also makes the
    batch-8 reproduction disagree, so exit code 1 (reproduction outside
    tolerance) is the correct, informative outcome here.
    """
    d = make_eval_dir("full", n=896, dim=16, seed=45)
    arr = np.load(d / "projected_view0.npy")
    arr[5] = arr[4]
    np.save(d / "projected_view0.npy", arr)
    out = tmp_path / "out"
    assert run(["--eval-dir", "v=%s" % d, "--out", str(out)]) == 1
    inv = read_json(out / "CMRI_model-General" / "v" / "inventory.json")
    assert inv["array_health"]["projected_view0"]["exact_duplicate_rows"] == 1
    assert any("false negatives" in w for w in inv["warnings"]), inv["warnings"]
    entry = read_json(out / "CMRI_model-General" / "completion_report.json")["splits"]["v"]
    assert entry["batch8_reproduction"]["batch8_reproduced"] is False

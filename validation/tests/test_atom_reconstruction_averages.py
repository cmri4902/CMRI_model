"""CMRI_model Task 2: the three masked-atom averages and the support policy.

LOCAL SYNTHETIC tests against fixture CSVs in the exact schema the historical
evaluator wrote. They establish the arithmetic and the policy, not any result
about the real 10K splits.

What is asserted
----------------
* micro = total correct / total masked targets, matching the recorded
  `masked_atom_accuracy`, unchanged from the original definition;
* the all-element macro average includes EVERY element with support, so rare
  poorly predicted atoms pull it down (and it is far below the micro average);
* the frequent-element subset is chosen by TRAINING SUPPORT only, frozen on
  training and applied unchanged to validation;
* a zero-support class is reported `unavailable`, never 0% or 100%, and never
  enters a mean;
* an element that is frequent in training but absent from validation is
  FLAGGED, not silently dropped;
* dictionary special tokens are excluded from element means by a documented
  rule, and the micro average is reported both ways;
* majority-class baselines are defined from TRAINING labels and computed
  under each averaging scheme;
* the min-support sensitivity table covers 20/100/500/1000 and reports the
  excluded elements;
* a corrupted derived column (accuracy that disagrees with correct/targets)
  is reported as an input problem rather than used.
"""
import csv
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import atom_reconstruction_averages as A  # noqa: E402
from conftest import ATOM_FIELDS, make_atom_csv, write_csv  # noqa: E402


def run(tmp_path, train_dir, valid_dir, min_support=500):
    out = tmp_path / ("out_%d" % min_support)
    rc = A.main(["--train", str(train_dir), "--validation", str(valid_dir),
                 "--out", str(out), "--min-support", str(min_support), "--force"])
    with open(out / "atom_reconstruction_averages.json", encoding="utf-8") as fh:
        return rc, json.load(fh), out


@pytest.fixture
def splits(make_eval_dir):
    train = make_eval_dir("train_10k_batch8", n=400, seed=1, atom_scale=1.0)
    valid = make_eval_dir("full_10k_batch8", n=400, seed=2, atom_scale=0.1)
    return train, valid


# ------------------------------------------------------------------ the three
def test_micro_matches_the_recorded_original_number(tmp_path, splits):
    _, result, _ = run(tmp_path, *splits)
    for split in ("train", "validation"):
        s = result["splits"][split]
        assert s["micro"]["matches_recorded_masked_atom_accuracy"] is True
        assert s["micro"]["accuracy"] == pytest.approx(
            s["totals"]["correct"] / s["totals"]["masked_targets"])
        assert "ORIGINAL" in s["micro"]["definition"]


def test_all_element_macro_is_much_lower_than_micro(tmp_path, splits):
    """The point of the reviewer's request: rare atoms are not hidden."""
    _, result, _ = run(tmp_path, *splits)
    s = result["splits"]["train"]
    micro = s["micro"]["accuracy"]
    macro = s["macro_all_elements"]["macro_accuracy"]
    assert macro < micro - 0.1, (macro, micro)
    # the worst element really is in the average
    per = s["macro_all_elements"]["per_element_accuracy"]
    assert "P" in per and per["P"] < 0.3
    assert "I" in per and per["I"] < 0.6


def test_frequent_subset_is_supplementary_and_higher_than_the_all_element_macro(tmp_path, splits):
    _, result, _ = run(tmp_path, *splits)
    s = result["splits"]["train"]
    sub = s["macro_frequent_elements_SUPPLEMENTARY"]
    assert "SUPPLEMENTARY" in sub["definition"]
    assert "not a replacement" in sub["definition"]
    assert sub["macro_accuracy"] > s["macro_all_elements"]["macro_accuracy"]
    # all three are present together
    assert s["micro"]["accuracy"] is not None
    assert s["macro_all_elements"]["macro_accuracy"] is not None


def test_the_frequent_set_is_frequency_based_and_frozen_on_training(tmp_path, splits):
    _, result, _ = run(tmp_path, *splits)
    frozen = result["frozen_frequent_element_set"]
    assert frozen["min_support"] == 500
    assert set(frozen["elements"]) == {"C", "O", "N", "S", "F", "Cl"}
    assert all(frozen["training_support"][e] >= 500 for e in frozen["elements"])
    assert "frequency, never accuracy" in result["policy"]["frequent_element_criterion"]
    assert "training split" in result["policy"]["frozen_on"]
    # the same frozen set is used for validation, where support is 10x smaller
    assert set(result["splits"]["validation"]
               ["macro_frequent_elements_SUPPLEMENTARY"]["elements_averaged"]
               ) <= set(frozen["elements"])
    # Br/I/P are excluded by support, not by accuracy
    excluded = dict(frozen["elements_excluded_by_support"])
    assert set(excluded) == {"Br", "I", "P", "Si"}


def test_rare_elements_are_retained_in_the_per_element_table(tmp_path, splits):
    _, result, out = run(tmp_path, *splits)
    with open(out / "per_element_accuracy.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    train_rows = {r["token_symbol"]: r for r in rows if r["split"] == "train"}
    for symbol in ("C", "O", "N", "S", "F", "Cl", "Br", "I", "P", "Si"):
        assert symbol in train_rows, symbol
    assert train_rows["Br"]["in_frozen_frequent_set"] == "False"
    assert int(train_rows["Br"]["masked_targets"]) == 120
    assert int(train_rows["Br"]["correct"]) == 78
    assert train_rows["Br"]["target_fraction"]


# ------------------------------------------------------------- zero support
def test_zero_support_is_unavailable_not_zero_or_one(tmp_path, splits):
    _, result, out = run(tmp_path, *splits)
    with open(out / "per_element_accuracy.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["token_symbol"] == "Si"]
    for r in rows:
        assert r["accuracy"] == ""
        assert r["status"].startswith("unavailable")
    for split in ("train", "validation"):
        s = result["splits"][split]
        assert "Si" not in s["macro_all_elements"]["elements_averaged"]
        assert "Si" not in s["macro_all_elements"]["per_element_accuracy"]


def test_a_frozen_element_absent_from_validation_is_flagged(tmp_path, make_eval_dir):
    elements = [(4, "C", 60000, 59400), (5, "O", 12000, 11640), (9, "Cl", 600, 468)]
    train = make_eval_dir("train_f", n=100, seed=3, elements=elements)
    # validation has no Cl at all
    valid = make_eval_dir("valid_f", n=100, seed=4,
                          elements=[(4, "C", 6000, 5940), (5, "O", 1200, 1164),
                                    (9, "Cl", 0, 0)])
    _, result, _ = run(train.parent, train, valid)
    s = result["splits"]["validation"]
    assert s["macro_frequent_elements_SUPPLEMENTARY"][
        "frozen_elements_without_support_in_this_split"] == ["Cl"]
    assert any("Cl" in f and "unavailable" in f for f in s["flags"]), s["flags"]
    assert "Cl" not in s["macro_frequent_elements_SUPPLEMENTARY"]["elements_averaged"]


def test_an_element_only_in_validation_is_flagged(tmp_path, make_eval_dir):
    train = make_eval_dir("train_n", n=100, seed=5,
                          elements=[(4, "C", 60000, 59400), (5, "O", 12000, 11640)])
    valid = make_eval_dir("valid_n", n=100, seed=6,
                          elements=[(4, "C", 6000, 5940), (5, "O", 1200, 1164),
                                    (20, "Se", 7, 1)])
    _, result, _ = run(train.parent, train, valid)
    flags = result["splits"]["validation"]["flags"]
    assert any("Se" in f and "not in the training table" in f for f in flags), flags
    assert "Se" in result["splits"]["validation"]["macro_all_elements"]["elements_averaged"]


# ------------------------------------------------------------- special tokens
def test_special_tokens_are_excluded_by_a_documented_rule(tmp_path, splits):
    _, result, _ = run(tmp_path, *splits)
    excluded = {e["token_symbol"]: e for e in
                result["non_element_rows_excluded_from_element_analysis"]}
    assert "[MASK]" in excluded
    assert excluded["[MASK]"]["reason"] == "dictionary special token"
    assert excluded["[MASK]"]["masked_targets"] == 50          # support is reported, not hidden
    assert "special_token_exclusion_rule" in result["policy"]
    # and the micro average is given BOTH ways so the effect is visible
    s = result["splits"]["train"]
    assert s["micro"]["accuracy"] != s["micro_elements_only"]["accuracy"]
    assert s["totals"]["masked_targets"] > s["totals"]["masked_targets_elements_only"]


@pytest.mark.parametrize("symbol, is_element", [
    ("C", True), ("Cl", True), ("Se", True), ("U", True),
    ("[MASK]", False), ("<s>", False), ("</s>", False), ("<pad>", False), ("<unk>", False),
    ("Xx", False), ("Zz", False), ("", False), ("CC", False),
])
def test_token_classification(symbol, is_element):
    assert A.classify_token(symbol)[0] is is_element


# ---------------------------------------------------------------- baselines
def test_majority_baseline_comes_from_training_labels(tmp_path, splits):
    _, result, _ = run(tmp_path, *splits)
    assert result["majority_class_from_training"]["token_symbol"] == "C"
    for split in ("train", "validation"):
        b = result["splits"][split]["baselines"]
        assert b["micro"]["majority_class_symbol"] == "C"
        # micro baseline = C's share of THIS split
        s = result["splits"][split]
        c_support = next(v for k, v in
                         s["macro_all_elements"]["per_element_accuracy"].items() if k == "C")
        assert c_support is not None
        assert 0 < b["micro"]["micro_baseline_accuracy"] < 1
        # macro baseline = 1/K, the constant predictor is right on one element
        k = b["macro_all_elements"]["macro_baseline_k"]
        assert b["macro_all_elements"]["macro_baseline_accuracy"] == pytest.approx(1.0 / k)
        assert b["macro_frequent_elements"]["macro_baseline_accuracy"] == pytest.approx(
            1.0 / b["macro_frequent_elements"]["macro_baseline_k"])


def test_model_beats_the_baseline_under_every_scheme(tmp_path, splits):
    _, result, _ = run(tmp_path, *splits)
    s = result["splits"]["train"]
    assert s["micro"]["accuracy"] > s["baselines"]["micro"]["micro_baseline_accuracy"]
    assert (s["macro_all_elements"]["macro_accuracy"]
            > s["baselines"]["macro_all_elements"]["macro_baseline_accuracy"])


# -------------------------------------------------------------- sensitivity
def test_sensitivity_table_covers_the_required_supports(tmp_path, splits):
    _, result, out = run(tmp_path, *splits)
    supports = [row["min_support"] for row in result["sensitivity_min_support"]]
    for want in (20, 100, 500, 1000):
        assert want in supports
    default = [r for r in result["sensitivity_min_support"] if r["is_default"]]
    assert len(default) == 1 and default[0]["min_support"] == 500
    # a higher cut keeps fewer elements and reports which were excluded
    rows = {r["min_support"]: r for r in result["sensitivity_min_support"]}
    assert rows[20]["n_elements"] >= rows[500]["n_elements"] >= rows[1000]["n_elements"]
    assert "P" in rows[20]["elements_excluded"]              # support 15 < 20
    assert "Br" in rows[500]["elements_excluded"]
    assert set(rows[1000]["elements"]) <= set(rows[500]["elements"])
    assert (out / "sensitivity_min_support.csv").is_file()


def test_a_different_min_support_changes_the_frozen_set(tmp_path, splits):
    _, r100, _ = run(tmp_path, *splits, min_support=100)
    _, r500, _ = run(tmp_path, *splits, min_support=500)
    assert "Br" in r100["frozen_frequent_element_set"]["elements"]
    assert "Br" not in r500["frozen_frequent_element_set"]["elements"]


# ------------------------------------------------------------ input integrity
def test_a_corrupted_accuracy_column_is_reported_not_used(tmp_path, make_eval_dir):
    train = make_eval_dir("train_c", n=100, seed=7)
    valid = make_eval_dir("valid_c", n=100, seed=8)
    path = train / "atom_token_class_accuracy.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rows[0]["accuracy"] = "0.999999"                     # disagrees with correct/targets
    write_csv(path, rows, ATOM_FIELDS)
    rc, result, _ = run(tmp_path, train, valid)
    assert rc == 1
    problems = result["input_problems"]["train"]
    assert any("recorded accuracy" in p for p in problems), problems
    # the recomputed value is used, not the corrupted one
    s = result["splits"]["train"]
    assert s["macro_all_elements"]["per_element_accuracy"]["C"] == pytest.approx(59400 / 60000)


def test_counts_inconsistent_with_the_summary_are_reported(tmp_path, make_eval_dir):
    train = make_eval_dir("train_s", n=100, seed=9)
    valid = make_eval_dir("valid_s", n=100, seed=10)
    with open(train / "evaluation_summary.json", encoding="utf-8") as fh:
        summary = json.load(fh)
    summary["masked_tokens"] = 123
    with open(train / "evaluation_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh)
    rc, result, _ = run(tmp_path, train, valid)
    assert rc == 1
    assert any("masked_tokens" in p for p in result["input_problems"]["train"])


def test_correct_above_targets_is_reported(tmp_path, make_eval_dir):
    """correct > masked_targets is impossible; it must be reported, not averaged."""
    train = make_eval_dir("train_b", n=100, seed=11, elements=[(4, "C", 100, 90)])
    valid = make_eval_dir("valid_b", n=100, seed=12, elements=[(4, "C", 100, 90)])
    # write the impossible row directly: the fixture builder clamps counts
    write_csv(train / "atom_token_class_accuracy.csv",
              [{"token_id": 4, "token_symbol": "C", "masked_targets": 100, "correct": 150,
                "accuracy": "", "target_fraction": ""}],
              ATOM_FIELDS)
    rc, result, _ = run(tmp_path, train, valid)
    assert rc == 1
    assert any("not within" in p for p in result["input_problems"]["train"]),         result["input_problems"]["train"]


def test_a_missing_atom_csv_is_an_error(tmp_path, make_eval_dir):
    train = make_eval_dir("train_m", n=100, seed=13, drop=("atom_token_class_accuracy.csv",))
    valid = make_eval_dir("valid_m", n=100, seed=14)
    with pytest.raises(FileNotFoundError):
        A.load_atom_table(train)


def test_existing_output_is_not_overwritten_without_force(tmp_path, splits):
    train, valid = splits
    out = tmp_path / "guarded"
    out.mkdir()
    (out / "something.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="force"):
        A.main(["--train", str(train), "--validation", str(valid), "--out", str(out)])


def test_provenance_is_recorded(tmp_path, splits):
    _, result, _ = run(tmp_path, *splits)
    for split in ("train", "validation"):
        s = result["splits"][split]
        assert len(s["atom_csv_sha256"]) == 64
        assert s["recorded_summary"]["checkpoint_sha256"]
        assert s["recorded_summary"]["manifest_sha256"]
    assert result["environment"]["script_sha256"]

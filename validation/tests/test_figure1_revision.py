"""CMRI_model Task 4: the revised Figure 1 renders, and its SVG stays editable.

LOCAL SYNTHETIC tests. They render the figure from fixture inputs in a temp
directory. They prove the code path, the typography policy and the panel
labelling; they are not the production figure and contain no real result.

What is asserted
----------------
* the figure renders end to end and writes both SVG and PNG;
* the SVG contains real <text> elements and no embedded raster image, i.e.
  labels are editable and vector panels were not rasterised;
* `svg.fonttype` is 'none' and the font actually used is recorded;
* panel a carries all THREE averages and their baselines;
* panel d includes every element with support, rare ones included, and marks
  a zero-support class as unavailable rather than 0%;
* panel f keeps the batch-448 and batch-8 series apart and says so;
* a missing input makes the panel say so instead of inventing data;
* the data tables and the provenance file are written next to the figure.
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

matplotlib = pytest.importorskip("matplotlib", reason="matplotlib is required for figure tests")
matplotlib.use("Agg")

import atom_reconstruction_averages as A  # noqa: E402
import cmri_figure_style as S  # noqa: E402
import evaluate_contrastive_batch448 as E  # noqa: E402
import figure1_revision as F  # noqa: E402


@pytest.fixture
def inputs(tmp_path, make_eval_dir):
    """Produce the real Task 2 and Task 3 outputs from fixture evaluations."""
    train = make_eval_dir("train_10k_batch8", n=896, dim=16, seed=51)
    valid = make_eval_dir("full_10k_batch8", n=896, dim=16, seed=52, atom_scale=0.1)

    atom_out = tmp_path / "atom"
    assert A.main(["--train", str(train), "--validation", str(valid),
                   "--out", str(atom_out), "--min-support", "500"]) == 0

    contrastive_out = tmp_path / "contrastive"
    assert E.main(["--eval-dir", "validation=%s" % valid, "--out", str(contrastive_out),
                   "--group-size", "448"]) == 0

    return {
        "atom_json": atom_out / "atom_reconstruction_averages.json",
        "per_element": atom_out / "per_element_accuracy.csv",
        "contrastive": (contrastive_out / "CMRI_model-General" / "completion_report.json"),
        "eval_dir": valid,
        "figures": tmp_path / "figures",
        "evidence": tmp_path / "evidence",
    }


def run_figure(inputs, extra=()):
    return F.main([
        "--atom-json", str(inputs["atom_json"]),
        "--per-element-csv", str(inputs["per_element"]),
        "--contrastive", str(inputs["contrastive"]),
        "--eval-dir", str(inputs["eval_dir"]),
        "--out-figures", str(inputs["figures"]),
        "--out-evidence", str(inputs["evidence"]),
        *extra,
    ])


def provenance(inputs):
    with open(inputs["evidence"] / "figure1_revision_provenance.json", encoding="utf-8") as fh:
        return json.load(fh)


def table(inputs, name):
    with open(inputs["evidence"] / ("%s.csv" % name), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------ rendering
def test_figure_renders_and_writes_svg_and_png(inputs):
    assert run_figure(inputs) == 0
    svg = inputs["figures"] / (F.STEM + ".svg")
    png = inputs["figures"] / (F.STEM + ".png")
    assert svg.is_file() and png.is_file()
    assert svg.stat().st_size > 20_000
    assert png.stat().st_size > 20_000


def test_svg_labels_stay_editable_text(inputs):
    assert run_figure(inputs) == 0
    check = S.svg_text_is_editable(inputs["figures"] / (F.STEM + ".svg"))
    assert check["has_text_elements"] is True
    assert check["n_text_elements"] > 50
    assert check["has_embedded_raster"] is False, "a vector panel was rasterised into the SVG"
    assert check["uses_glyph_paths"] is False, "labels were converted to glyph paths"


def test_typography_policy_is_recorded(inputs):
    assert run_figure(inputs) == 0
    typo = provenance(inputs)["typography"]
    assert typo["svg_fonttype"] == "none"
    assert typo["text_is_text_not_paths"] is True
    assert typo["font_in_use"] in S.APPROVED_FONTS
    assert S.APPROVED_FONTS[0] == "Arial"
    assert typo["note"]


def test_sizes_match_the_v3_style():
    S.apply_style()
    assert matplotlib.rcParams["axes.titlesize"] == 12
    assert matplotlib.rcParams["font.size"] == 11
    assert S.PANEL_LETTER_SIZE == 15
    assert matplotlib.rcParams["axes.spines.top"] is False
    assert matplotlib.rcParams["axes.spines.right"] is False


# -------------------------------------------------------------------- panel a
def test_panel_a_carries_three_averages_with_baselines(inputs):
    assert run_figure(inputs) == 0
    rows = table(inputs, "panel_a_atom_averages")
    schemes = {r["scheme"] for r in rows}
    assert schemes == {"micro", "macro_all", "macro_freq"}
    assert {r["split"] for r in rows} == {"train", "validation"}
    for r in rows:
        assert r["baseline_percent"] not in ("", None)
        assert float(r["accuracy_percent"]) > float(r["baseline_percent"])
    # the all-element macro really is below the micro average
    by = {(r["split"], r["scheme"]): float(r["accuracy_percent"]) for r in rows}
    assert by[("train", "macro_all")] < by[("train", "micro")]


def test_the_frequent_subset_is_marked_supplementary(inputs):
    assert run_figure(inputs) == 0
    rows = table(inputs, "panel_a_atom_averages")
    label = next(r["label"] for r in rows if r["scheme"] == "macro_freq")
    assert "supplementary" in label.lower()
    assert "SUPPLEMENTARY" in json.dumps(provenance(inputs)["caveats"])


# -------------------------------------------------------------------- panel d
def test_panel_d_keeps_every_element_including_rare_and_zero_support(inputs):
    assert run_figure(inputs) == 0
    rows = table(inputs, "panel_d_per_element")
    symbols = {r["token_symbol"] for r in rows}
    for rare in ("Br", "I", "P"):
        assert rare in symbols, rare
    assert "Si" in symbols                       # zero support, still shown
    si = next(r for r in rows if r["token_symbol"] == "Si")
    assert si["accuracy_percent"] == ""          # not 0.0, not 100.0
    assert si["status"].startswith("unavailable")
    # the frozen set is marked, not used to drop anything
    assert {r["in_frozen_frequent_set"] for r in rows} == {"True", "False"}
    assert all(r["token_symbol"] != "[MASK]" for r in rows)   # special token excluded


def test_panel_d_is_ordered_by_support(inputs):
    assert run_figure(inputs) == 0
    rows = table(inputs, "panel_d_per_element")
    supports = [int(r["masked_targets"]) for r in rows]
    assert supports == sorted(supports, reverse=True)


# -------------------------------------------------------------------- panel f
def test_panel_f_keeps_the_group_sizes_apart(inputs):
    assert run_figure(inputs) == 0
    rows = table(inputs, "panel_f_contrastive")
    kinds = {r["series"] for r in rows}
    assert "frozen_448" in kinds and "frozen_8" in kinds
    by = {r["series"]: float(r["mean"]) for r in rows}
    assert by["frozen_448"] > by["frozen_8"]
    labels = " ".join(r["label"] for r in rows)
    assert "894 negatives/anchor" in labels and "14 negatives/anchor" in labels
    caveats = " ".join(provenance(inputs)["caveats"])
    assert "0.624" in caveats and "WEIGHTED" in caveats


def test_panel_f_includes_a_historical_training_value_when_given(inputs, tmp_path):
    history = tmp_path / "history.json"
    history.write_text(json.dumps({"batch448_training_contrastive_loss": 0.0431}),
                       encoding="utf-8")
    assert run_figure(inputs, ["--history", str(history)]) == 0
    rows = table(inputs, "panel_f_contrastive")
    training = [r for r in rows if r["series"] == "training_448"]
    assert len(training) == 1
    assert float(training[0]["mean"]) == pytest.approx(0.0431)
    assert "TRAINING" in training[0]["label"]


def test_the_remainder_is_its_own_series(inputs, tmp_path, make_eval_dir):
    """At n=10,000 the final 144 records are a separate column, never merged."""
    valid = make_eval_dir("full_10k", n=10_000, dim=16, seed=53)
    out = tmp_path / "c2"
    assert E.main(["--eval-dir", "validation=%s" % valid, "--out", str(out)]) == 0
    report = out / "CMRI_model-General" / "completion_report.json"
    figures = tmp_path / "f2"
    evidence = tmp_path / "e2"
    assert F.main(["--atom-json", str(inputs["atom_json"]),
                   "--per-element-csv", str(inputs["per_element"]),
                   "--contrastive", str(report), "--eval-dir", str(valid),
                   "--out-figures", str(figures), "--out-evidence", str(evidence)]) == 0
    with open(evidence / "panel_f_contrastive.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    kinds = {r["series"]: r for r in rows}
    assert "remainder" in kinds
    assert int(kinds["remainder"]["n"]) == 1
    assert int(kinds["frozen_448"]["n"]) == 22
    assert "reported apart" in kinds["remainder"]["label"]


# ------------------------------------------------------- preserved + missing
def test_preserved_panels_are_reproduced(inputs):
    assert run_figure(inputs) == 0
    assert table(inputs, "panel_b_geometry")
    assert table(inputs, "panel_e_per_view")
    prov = provenance(inputs)
    assert set(prov["preserved_panels"]) == {"b", "c", "e"}
    assert set(prov["revised_panels"]) == {"a", "d", "f"}
    assert prov["original_figure_stem"] == "CMRI_Model_Figure1_general_pretraining"


def test_a_missing_input_says_so_instead_of_inventing_data(tmp_path):
    figures = tmp_path / "f"
    evidence = tmp_path / "e"
    assert F.main(["--out-figures", str(figures), "--out-evidence", str(evidence)]) == 0
    svg = (figures / (F.STEM + ".svg")).read_text(encoding="utf-8", errors="replace")
    assert "not provided" in svg
    prov = provenance({"evidence": evidence})
    assert all(v is None for v in prov["inputs"].values())
    assert any("missing input, not a result" in c for c in prov["caveats"])


def test_figure_stem_is_distinct_from_the_original(inputs):
    assert run_figure(inputs) == 0
    assert F.STEM != F.ORIGINAL_STEM
    assert F.ORIGINAL_STEM in F.STEM           # discoverable as the revision of it
    assert "pi_revision" in F.STEM
    # the original figure files are not touched by this script
    assert not (inputs["figures"] / (F.ORIGINAL_STEM + ".svg")).exists()

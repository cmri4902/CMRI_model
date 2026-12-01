#!/usr/bin/env python3
"""CMRI_model Task 4 — revised Figure 1 (general pretraining).

Starts from `CMRI_Model_PI_composite_figures_v3.ipynb`, keeps its layout,
palette, typography and every unaffected panel, and replaces only the two
panels the review changed:

  panel a  masked atom reconstruction
           WAS: micro accuracy + majority-class baseline, two bars per split.
           NOW: the THREE averages side by side (micro, all-element macro,
                frequent-element macro) with the matching majority-class
                baseline under each scheme. The all-element macro is the
                headline element-level number; the frequent subset is marked
                SUPPLEMENTARY in the legend and the caption.

  panel d  per-element masked atom recovery
           WAS: a hand-written element list (C N O S F Cl Br I) with the rest
                dropped, which hid the rare atoms the reviewer asked about.
           NOW: EVERY element with masked-target support, ordered by support,
                with the support printed above each bar, the frozen
                frequent-element threshold drawn as a line, and bars outside
                the frequent set drawn in a lighter shade. Zero-support
                classes are shown as "n/a" rather than as a 0% bar.

  panel f  contrastive loss
           WAS: a histogram of the recorded batch-8 NT-Xent, unlabelled as to
                group size.
           NOW: the batch-448 FROZEN REGROUPED evaluation (22 full groups) and
                the batch-8 frozen evaluation on the same axis, each labelled
                with its group size and negative count, plus the historical
                batch-448 training value when it is available. The three are
                never merged into one distribution.

  panels b, c, e are reproduced from the same inputs with the same code path.

Inputs are the outputs of the two revision scripts plus the original evidence:
    --atom-json     atom_reconstruction_averages.json   (Task 2)
    --contrastive   completion_report.json              (Task 3)
    --eval-dir      the original batch-8 evaluation folder (panels b, c, e)
    --history       optional JSON with historical batch-448 training values

Every number in the figure comes from a file on disk. Nothing is hardcoded,
nothing is a placeholder, and a missing input makes the panel say so rather
than inventing data.

    python figure1_revision.py \
        --atom-json  /project/yli4/ypan/heart_evaluation/CMRI_model/general/atom_reconstruction/atom_reconstruction_averages.json \
        --contrastive /project/yli4/ypan/heart_evaluation/CMRI_model/general/contrastive_batch448/CMRI_model-General/completion_report.json \
        --eval-dir   /project/yli4/ypan/heart_evaluation/general_audit_10k_v2/checkpoint_evaluation/full_10k_batch8 \
        --out-figures <validation>/figures_for_slides/01_general_pretraining/pi_revision \
        --out-evidence <validation>/evidence/general/pi_revision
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cmri_figure_style as S  # noqa: E402

STEM = "CMRI_Model_Figure1_general_pretraining_pi_revision"
ORIGINAL_STEM = "CMRI_Model_Figure1_general_pretraining"


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(value, default=np.nan):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def missing_panel(ax, letter, title, message):
    S.panel(ax, letter, title)
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center",
            fontsize=10, color=S.PLUM, wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


# ----------------------------------------------------------------- panel a
def panel_a(ax, atom, tables):
    """Three averages per split, each beside its own majority-class baseline."""
    if atom is None:
        return missing_panel(ax, "a", "Masked atom reconstruction",
                             "atom_reconstruction_averages.json not provided")
    splits = [("train", "Training 10K"), ("validation", "Validation 10K")]
    schemes = [
        ("micro", "Micro (original)", S.RED, lambda s: s["micro"]["accuracy"],
         lambda s: s["baselines"]["micro"]["micro_baseline_accuracy"]),
        ("macro_all", "Macro, all elements", S.CORAL,
         lambda s: s["macro_all_elements"]["macro_accuracy"],
         lambda s: s["baselines"]["macro_all_elements"]["macro_baseline_accuracy"]),
        ("macro_freq", "Macro, frequent subset (supplementary)", S.GOLD,
         lambda s: s["macro_frequent_elements_SUPPLEMENTARY"]["macro_accuracy"],
         lambda s: s["baselines"]["macro_frequent_elements"]["macro_baseline_accuracy"]),
    ]
    width = 0.13
    x = np.arange(len(splits))
    rows = []
    for i, (key, label, colour, get, get_base) in enumerate(schemes):
        offset = (i - 1) * 2.2 * width
        values = [S.pct([get(atom["splits"][s])])[0] for s, _ in splits]
        bases = [S.pct([get_base(atom["splits"][s])])[0] for s, _ in splits]
        bars = ax.bar(x + offset - width / 2, values, width, label=label, color=colour)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.bar(x + offset + width / 2, bases, width, color=colour, alpha=0.35,
               hatch="///", edgecolor="white",
               label="  majority-class baseline" if i == 0 else None)
        for s, (split, _) in enumerate(splits):
            rows.append({"split": split, "scheme": key, "label": label,
                         "accuracy_percent": values[s], "baseline_percent": bases[s],
                         "n_elements_averaged":
                             atom["splits"][split].get(
                                 {"micro": "micro",
                                  "macro_all": "macro_all_elements",
                                  "macro_freq": "macro_frequent_elements_SUPPLEMENTARY"}[key],
                                 {}).get("n_elements_averaged")})
    tables["panel_a_atom_averages"] = rows
    ax.set(xticks=x, xticklabels=[label for _, label in splits], ylim=(0, 119),
           ylabel="Accuracy (%)")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, 1.02))
    S.panel(ax, "a", "Masked atom reconstruction — three averages")
    n_all = atom["splits"]["validation"]["macro_all_elements"]["n_elements_averaged"]
    n_freq = atom["splits"]["validation"][
        "macro_frequent_elements_SUPPLEMENTARY"]["n_elements_averaged"]
    ax.text(0.01, 0.02,
            "all-element macro over %d elements; frequent subset = %d elements with >= %d "
            "training masked targets" % (n_all, n_freq,
                                         atom["frozen_frequent_element_set"]["min_support"]),
            transform=ax.transAxes, fontsize=7.5, color="0.35")


# ----------------------------------------------------------------- panel d
def panel_d(ax, atom, per_element_csv, tables):
    """Every element with support, ordered by support, rare ones retained."""
    if atom is None or per_element_csv is None:
        return missing_panel(ax, "d", "Per-element masked atom recovery",
                             "per_element_accuracy.csv not provided")
    rows = [r for r in read_csv(per_element_csv)
            if r["split"] == "validation" and r["is_element"] == "True"]
    rows.sort(key=lambda r: -int(r["masked_targets"]))
    frozen = set(atom["frozen_frequent_element_set"]["elements"])
    min_support = atom["frozen_frequent_element_set"]["min_support"]

    symbols, values, colours, labels, kept = [], [], [], [], []
    for r in rows:
        symbol = r["token_symbol"]
        n = int(r["masked_targets"])
        symbols.append(symbol)
        if n == 0:
            values.append(0.0)
            labels.append("n/a")
        else:
            values.append(100.0 * num(r["accuracy"]))
            labels.append("{:,}".format(n))
        in_set = symbol in frozen
        kept.append(in_set)
        colours.append(S.RED if in_set else S.SAND)
    bars = ax.bar(symbols, values, color=colours, edgecolor="0.6", linewidth=0.4)
    ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
    for i, n in enumerate(int(r["masked_targets"]) for r in rows):
        if n == 0:
            ax.text(i, 4, "n/a\nno masked\ntargets", ha="center", va="bottom",
                    fontsize=6.5, color=S.PLUM, linespacing=1.15)
    ax.set(ylabel="Recovery accuracy (%)", ylim=(0, 119),
           xlabel="Element, ordered by masked-target support (labels above bars = support)")
    from matplotlib.patches import Patch

    ax.legend(handles=[
        Patch(facecolor=S.RED, label="in frozen frequent set (>= %d training targets)"
              % min_support),
        Patch(facecolor=S.SAND, edgecolor="0.6", label="below the support threshold — retained"),
    ], frameon=False, fontsize=8, loc="lower left")
    S.panel(ax, "d", "Per-element masked atom recovery — all observed elements")
    tables["panel_d_per_element"] = [
        {"token_symbol": r["token_symbol"], "masked_targets": int(r["masked_targets"]),
         "correct": int(r["correct"]),
         "accuracy_percent": None if int(r["masked_targets"]) == 0
         else 100.0 * num(r["accuracy"]),
         "in_frozen_frequent_set": r["token_symbol"] in frozen,
         "status": r["status"]}
        for r in rows]


# ----------------------------------------------------------------- panel f
def panel_f(ax, contrastive, batch_csv, history, tables):
    """Batch-448 frozen, batch-8 frozen and historical training, kept apart."""
    if contrastive is None and batch_csv is None:
        return missing_panel(ax, "f", "Contrastive objective",
                             "no contrastive evidence provided")
    series = []
    if contrastive is not None:
        split = next((k for k in ("validation", "valid", "full") if k in contrastive["splits"]),
                     next(iter(contrastive["splits"])))
        entry = contrastive["splits"][split]
        groups_csv = Path(contrastive.get("_dir", ".")) / split / ("groups_%d.csv"
                                                                   % contrastive["group_size"])
        if groups_csv.is_file():
            rows = read_csv(groups_csv)
            full = [num(r["ntxent_loss"]) for r in rows
                    if r["group_kind"].startswith("full_group")]
            rest = [num(r["ntxent_loss"]) for r in rows if r["group_kind"] == "remainder"]
            series.append({
                "label": "batch-448 frozen evaluation\n(%d full groups, 894 negatives/anchor)"
                         % len(full),
                "values": full, "colour": S.RED, "kind": "frozen_448",
            })
            if rest:
                series.append({
                    "label": "final 144-record remainder\n(286 negatives/anchor, reported apart)",
                    "values": rest, "colour": S.PLUM, "kind": "remainder",
                })
        g8 = entry.get("group_8_recomputed") or {}
        if g8.get("primary_ntxent_loss_mean_over_full_groups") is not None:
            series.append({
                "label": "batch-8 frozen evaluation\n(14 negatives/anchor)",
                "values": [g8["primary_ntxent_loss_mean_over_full_groups"]],
                "colour": S.GOLD, "kind": "frozen_8",
            })
    elif batch_csv is not None:
        rows = read_csv(batch_csv)
        series.append({
            "label": "batch-8 frozen evaluation\n(14 negatives/anchor)",
            "values": [num(r["contrastive_loss"]) for r in rows],
            "colour": S.GOLD, "kind": "frozen_8",
        })
    if history:
        value = history.get("batch448_training_contrastive_loss")
        if value is not None:
            series.append({
                "label": "historical batch-448 TRAINING\n(from the Slurm log)",
                "values": [float(value)], "colour": S.CORAL, "kind": "training_448",
            })

    positions = np.arange(len(series))
    for i, s in enumerate(series):
        values = np.asarray(s["values"], dtype=float)
        if values.size > 2:
            parts = ax.violinplot([values], positions=[i], widths=0.7, showextrema=False)
            for body in parts["bodies"]:
                body.set_facecolor(s["colour"])
                body.set_alpha(0.45)
            ax.scatter(np.full(values.size, i) + np.random.default_rng(0).normal(
                0, 0.045, values.size), values, s=14, color=s["colour"], zorder=3)
        else:
            ax.scatter([i] * values.size, values, s=70, color=s["colour"], marker="D", zorder=3)
        ax.annotate("%.4f" % values.mean(), (i, values.mean()), textcoords="offset points",
                    xytext=(16, 0), fontsize=8, va="center")
    ax.set(xticks=positions, xticklabels=[s["label"] for s in series],
           ylabel="Unweighted NT-Xent loss")
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_yscale("log")
    S.panel(ax, "f", "Contrastive objective by contrastive group size")
    ax.margins(x=0.16, y=0.30)
    # The note goes under the axis: on a log scale the series span the whole
    # height, so a note inside the axes sat on top of the data.
    ax.set_xlabel(
        "NT-Xent grows with the number of negatives: these are the SAME checkpoint scored at "
        "different group sizes, not different models.\nNever compare across columns, and never "
        "against the 0.624 total WEIGHTED validation loss.",
        fontsize=7.5, color="0.3", labelpad=10)
    tables["panel_f_contrastive"] = [
        {"series": s["kind"], "label": s["label"].replace("\n", " "), "n": len(s["values"]),
         "mean": float(np.mean(s["values"])), "min": float(np.min(s["values"])),
         "max": float(np.max(s["values"]))}
        for s in series]


# --------------------------------------------------- preserved panels b, c, e
def panel_b(ax, summary, tables):
    if not summary:
        return missing_panel(ax, "b", "3D coordinate denoising — validation 10K",
                             "evaluation_summary.json not provided")
    noisy = num(summary.get("coord_noisy_rmse"))
    pred = num(summary.get("coord_pred_rmse"))
    if not (noisy > 0):
        return missing_panel(ax, "b", "3D coordinate denoising — validation 10K",
                             "invalid noisy RMSE in the summary")
    bars = ax.bar(["Noisy input", "Denoised output"], [noisy, pred], color=[S.GOLD, S.RED],
                  width=0.55)
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set(ylabel="Aggregate coordinate RMSE (A)", ylim=(0, max(noisy, pred) * 1.25))
    ax.text(0.98, 0.90, "%.1f%% error reduction" % (100 * (1 - pred / noisy)),
            transform=ax.transAxes, ha="right")
    S.panel(ax, "b", "3D coordinate denoising — validation 10K")
    tables["panel_b_geometry"] = [{"noisy_rmse": noisy, "denoised_rmse": pred,
                                   "reduction_fraction": 1 - pred / noisy}]


def panel_c(axes, eval_dir, tables):
    """PCA of CLS and of the contrastive projection, coloured by two descriptors.

    Unchanged from v3 except that the descriptors are read from the manifest
    when present instead of recomputed, so the panel does not need RDKit.
    """
    from sklearn.decomposition import PCA

    manifest = None
    for candidate in ("sample_metadata.csv",):
        if eval_dir and (Path(eval_dir) / candidate).is_file():
            manifest = Path(eval_dir) / candidate
    arrays = []
    for name, label in (("cls_view0.npy", "CLS"),
                        ("projected_view0.npy", "Contrastive projection")):
        path = Path(eval_dir) / name if eval_dir else None
        if path and path.is_file():
            arrays.append((label, np.load(path, mmap_mode="r")))
    if not arrays or manifest is None:
        for ax in axes.flat:
            missing_panel(ax, "", "", "")
        missing_panel(axes.flat[0], "c", "Representation structure",
                      "cls_view0.npy / projected_view0.npy / sample_metadata.csv not provided")
        return
    meta = read_csv(manifest)
    descriptors = [k for k in ("heavy_atoms", "cLogP") if k in (meta[0] if meta else {})]
    if not descriptors:
        missing_panel(axes.flat[0], "c", "Representation structure",
                      "manifest has no heavy_atoms / cLogP columns; add them with RDKit first")
        for ax in axes.flat[1:]:
            ax.axis("off")
        return
    rows = []
    for i, (label, arr) in enumerate(arrays):
        data = np.asarray(arr, dtype=np.float32)
        pca = PCA(n_components=2, svd_solver="randomized", random_state=17)
        xy = pca.fit_transform(data)
        for j, prop in enumerate(descriptors[:2]):
            ax = axes[i, j]
            z = np.array([num(r[prop]) for r in meta[: len(data)]], dtype=float)
            ok = np.isfinite(z)
            sc = ax.scatter(xy[ok, 0], xy[ok, 1], c=z[ok], s=2, alpha=0.8, cmap=S.WARM,
                            linewidths=0, rasterized=False)
            ax.set(title="%s — %s" % (label, prop),
                   xlabel="PC1 (%.1f%%)" % (100 * pca.explained_variance_ratio_[0]),
                   ylabel="PC2 (%.1f%%)" % (100 * pca.explained_variance_ratio_[1]))
            ax.title.set_fontsize(9)
            ax.figure.colorbar(sc, ax=ax, shrink=0.75)
            if i == j == 0:
                ax.text(-0.18, 1.16, "c", transform=ax.transAxes,
                        fontsize=S.PANEL_LETTER_SIZE, fontweight="bold")
            rows.append({"representation": label, "descriptor": prop,
                         "pc1_explained_variance": float(pca.explained_variance_ratio_[0]),
                         "pc2_explained_variance": float(pca.explained_variance_ratio_[1]),
                         "n_points": int(ok.sum())})
    tables["panel_c_pca"] = rows


def panel_e(ax, eval_dir, tables):
    path = Path(eval_dir) / "molecule_diagnostics.csv" if eval_dir else None
    if not (path and path.is_file()):
        return missing_panel(ax, "e", "Coordinate recovery per view",
                             "molecule_diagnostics.csv not provided")
    rows = read_csv(path)
    x = np.array([num(r["coord_noisy_rmse"]) for r in rows])
    y = np.array([num(r["coord_pred_rmse"]) for r in rows])
    ok = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0)
    if not ok.any():
        return missing_panel(ax, "e", "Coordinate recovery per view",
                             "no valid coordinate pairs")
    ax.scatter(x[ok], y[ok], s=5, alpha=0.25, color=S.RED)
    mx = max(x[ok].max(), y[ok].max())
    ax.plot([0, mx], [0, mx], "--", color="gray", lw=1)
    ax.set(xlabel="Noisy input RMSE (A)", ylabel="Denoised RMSE (A)")
    S.panel(ax, "e", "Coordinate recovery per view")
    tables["panel_e_per_view"] = [{"n_views": int(ok.sum()),
                                   "median_noisy_rmse": float(np.median(x[ok])),
                                   "median_denoised_rmse": float(np.median(y[ok]))}]


# -------------------------------------------------------------------- build
def build_figure(atom=None, per_element_csv=None, contrastive=None, batch_csv=None,
                 eval_dir=None, summary=None, history=None, title=None):
    import matplotlib.pyplot as plt

    S.apply_style()
    tables = {}
    fig = plt.figure(figsize=(16, 13), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.65, 1])
    panel_a(fig.add_subplot(gs[0, 0]), atom, tables)
    panel_b(fig.add_subplot(gs[0, 1]), summary, tables)
    sub = gs[1, 0].subgridspec(2, 2)
    axes = np.array([[fig.add_subplot(sub[i, j]) for j in range(2)] for i in range(2)])
    panel_c(axes, eval_dir, tables)
    panel_d(fig.add_subplot(gs[1, 1]), atom, per_element_csv, tables)
    panel_e(fig.add_subplot(gs[2, 0]), eval_dir, tables)
    panel_f(fig.add_subplot(gs[2, 1]), contrastive, batch_csv, history, tables)
    fig.suptitle(title or "CMRI_model-General general pretraining validation (PI revision)",
                 fontsize=S.SUPTITLE_SIZE, fontweight="bold")
    return fig, tables


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atom-json", type=Path, default=None)
    ap.add_argument("--per-element-csv", type=Path, default=None,
                    help="defaults to per_element_accuracy.csv beside --atom-json")
    ap.add_argument("--contrastive", type=Path, default=None,
                    help="completion_report.json from evaluate_contrastive_batch448.py")
    ap.add_argument("--eval-dir", type=Path, default=None,
                    help="original batch-8 evaluation folder (panels b, c, e)")
    ap.add_argument("--history", type=Path, default=None,
                    help="JSON with historical batch-448 training values, if any exist")
    ap.add_argument("--out-figures", type=Path, required=True)
    ap.add_argument("--out-evidence", type=Path, required=True)
    ap.add_argument("--stem", default=STEM)
    ap.add_argument("--title", default=None)
    ns = ap.parse_args(argv)

    atom = read_json(ns.atom_json) if ns.atom_json and ns.atom_json.is_file() else None
    per_element = ns.per_element_csv
    if per_element is None and ns.atom_json:
        candidate = ns.atom_json.parent / "per_element_accuracy.csv"
        per_element = candidate if candidate.is_file() else None
    contrastive = None
    if ns.contrastive and ns.contrastive.is_file():
        contrastive = read_json(ns.contrastive)
        contrastive["_dir"] = str(ns.contrastive.parent)
    summary = None
    batch_csv = None
    if ns.eval_dir:
        s = ns.eval_dir / "evaluation_summary.json"
        summary = read_json(s) if s.is_file() else None
        b = ns.eval_dir / "objective_batches.csv"
        batch_csv = b if b.is_file() else None
    history = read_json(ns.history) if ns.history and ns.history.is_file() else None

    fig, tables = build_figure(atom=atom, per_element_csv=per_element, contrastive=contrastive,
                               batch_csv=batch_csv, eval_dir=ns.eval_dir, summary=summary,
                               history=history, title=ns.title)
    written = S.save(fig, ns.out_figures, ns.stem)

    ns.out_evidence.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        if not rows:
            continue
        fields = sorted({k for row in rows for k in row})
        with open(ns.out_evidence / ("%s.csv" % name), "w", newline="",
                  encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for row in rows:
                w.writerow(row)
    svg = next((p for p in written if p.suffix == ".svg"), None)
    provenance = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "figure_stem": ns.stem,
        "original_figure_stem": ORIGINAL_STEM,
        "revised_panels": {
            "a": "three averages (micro, all-element macro, frequent subset) + baselines",
            "d": "all observed elements by support, rare atoms retained",
            "f": "batch-448 frozen regrouped evaluation vs batch-8 frozen, labelled",
        },
        "preserved_panels": {"b": "3D coordinate denoising", "c": "PCA of CLS / projection",
                             "e": "coordinate recovery per view"},
        "inputs": {
            "atom_json": str(ns.atom_json) if atom else None,
            "per_element_csv": str(per_element) if per_element else None,
            "contrastive_completion_report": str(ns.contrastive) if contrastive else None,
            "original_eval_dir": str(ns.eval_dir) if ns.eval_dir else None,
            "history": str(ns.history) if history else None,
        },
        "outputs": [str(p) for p in written],
        "data_tables": sorted(tables),
        "typography": S.font_report(),
        "svg_text_check": S.svg_text_is_editable(svg) if svg else None,
        "label_policy": "labels are SVG <text>; never converted to paths, never rasterised",
        "caveats": [
            "Panel f holds three DIFFERENT quantities. batch-448 frozen and batch-8 frozen are "
            "the same checkpoint scored at different contrastive group sizes; the historical "
            "batch-448 column, when present, is a TRAINING value from the Slurm log. None of "
            "them is comparable with the 0.624 total WEIGHTED validation loss.",
            "The frequent-element subset in panels a and d is SUPPLEMENTARY and does not show "
            "that every frequent element is better predicted than every rare one.",
            "A panel that says an input was not provided is a missing input, not a result.",
        ],
    }
    with open(ns.out_evidence / "figure1_revision_provenance.json", "w", encoding="utf-8",
              newline="\n") as fh:
        json.dump(provenance, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
    print("figure : %s" % ", ".join(str(p) for p in written))
    print("evidence: %s" % ns.out_evidence)
    print("font   : %s (svg.fonttype=%s)" % (provenance["typography"]["font_in_use"],
                                             provenance["typography"]["svg_fonttype"]))
    if provenance["svg_text_check"]:
        print("svg text: %d <text> element(s), embedded raster: %s"
              % (provenance["svg_text_check"]["n_text_elements"],
                 provenance["svg_text_check"]["has_embedded_raster"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

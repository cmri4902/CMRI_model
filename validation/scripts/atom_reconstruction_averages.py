#!/usr/bin/env python3
"""CMRI_model Task 2 — three complementary masked-atom reconstruction averages.

WHY THREE NUMBERS
-----------------
The historical evaluation reported ONE accuracy: total correct masked
predictions / total masked targets. That is a **micro average**. Because the
masked-atom target distribution is dominated by carbon, a micro average is
almost entirely a carbon score and says nothing about rare elements. The
reviewer asked for element-level averaging. All three of the following are
reported together, and none replaces another:

  1. ``micro``                  total correct / total masked targets.
                                The original, unchanged number.
  2. ``macro_all_elements``     unweighted mean of per-element accuracy over
                                EVERY element with at least one masked target
                                in that split. This is the honest element-level
                                number: poorly predicted rare atoms pull it
                                down and are kept in the table.
  3. ``macro_frequent_elements`` unweighted mean over a frozen frequent-element
                                subset. SUPPLEMENTARY evidence only, never a
                                replacement for (2).

POLICY DECISIONS, STATED EXPLICITLY
-----------------------------------
* The frequent-element set is defined **by frequency alone** -- masked-target
  support in the TRAINING split -- never by prediction accuracy. Selecting
  elements by accuracy and then reporting their mean accuracy would be
  circular.
* The set is **frozen on training support** and the SAME set is applied to the
  validation split, so the two splits' subset macro averages are comparable.
  If a frozen element has no validation support it is reported as
  ``unavailable`` and flagged, not silently dropped and not scored 0% or 100%.
* ``--min-support`` default 500 masked training targets. This was chosen
  provisionally during review; the sensitivity table (20 / 100 / 500 / 1000)
  is always produced so the choice can be audited.
* Zero-support classes are reported as ``accuracy: null`` with
  ``status: "unavailable (no masked targets in this split)"``. They never
  enter any mean.
* **Special-token exclusion rule** (documented, applied only to the element
  analysis): a row is excluded from element averages when its
  ``token_symbol`` is one of the Uni-Core/Uni-Mol dictionary special tokens
  (``<s> </s> <pad> <unk> [MASK] [CLS] [SEP]``, case-insensitive) or is not a
  1-2 character chemical element symbol. Every excluded row is listed in the
  output with its support, and the micro average is computed BOTH ways
  (``micro`` over all rows as originally reported, and
  ``micro_elements_only``) so the effect of the rule is visible.

MAJORITY-CLASS BASELINE
-----------------------
A comparable baseline is given under each averaging scheme. The baseline
predictor always answers with the single most frequent masked target class in
the **training** split (never fitted on validation):

* micro baseline   = (that class's masked targets in this split) / (all masked
                     targets in this split)
* macro baselines  = 1 / K if the majority class is inside the averaged element
                     set, else 0, where K is the number of elements averaged.
                     (The constant predictor is right on exactly one element.)

CPU only. No inference. Recomputed from the CSVs; nothing is hardcoded from
earlier approximations.

USAGE
-----
    python atom_reconstruction_averages.py \
        --train  /project/yli4/ypan/heart_evaluation/general_audit_10k_v2/checkpoint_evaluation/train_10k_batch8 \
        --validation /project/yli4/ypan/heart_evaluation/general_audit_10k_v2/checkpoint_evaluation/full_10k_batch8 \
        --out /project/yli4/ypan/heart_evaluation/CMRI_model/general/atom_reconstruction \
        --min-support 500
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SPECIAL_TOKENS = {"<s>", "</s>", "<pad>", "<unk>", "[mask]", "[cls]", "[sep]", "<mask>", "<cls>"}

# IUPAC element symbols through oganesson. Membership, not a regex, so a stray
# two-letter token cannot pass as an element.
ELEMENTS = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
    "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og",
}
SENSITIVITY_SUPPORTS = (20, 100, 500, 1000)
SCHEMA_VERSION = "cmri_model.atom_reconstruction_averages/1"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path, chunk=4 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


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
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in fields})
    os.replace(tmp, path)


def classify_token(symbol):
    """(is_element, reason). The documented exclusion rule lives here."""
    raw = (symbol or "").strip()
    if raw.lower() in SPECIAL_TOKENS:
        return False, "dictionary special token"
    if not raw:
        return False, "empty token_symbol"
    if raw in ELEMENTS:
        return True, "chemical element symbol"
    if re.fullmatch(r"[A-Z][a-z]?", raw):
        return False, "1-2 character token that is not an IUPAC element symbol"
    return False, "not a chemical element symbol"


def load_atom_table(eval_dir):
    """Read atom_token_class_accuracy.csv exactly as the evaluator wrote it.

    Columns: token_id, token_symbol, masked_targets, correct, accuracy,
    target_fraction. ``accuracy`` and ``target_fraction`` are recomputed here
    from the integer counts and cross-checked against the recorded values, so
    a corrupted derived column cannot silently change a result.
    """
    eval_dir = Path(eval_dir)
    path = eval_dir / "atom_token_class_accuracy.csv"
    if not path.is_file():
        raise FileNotFoundError("missing %s" % path)
    with open(path, newline="", encoding="utf-8") as fh:
        raw = list(csv.DictReader(fh))
    if not raw:
        raise ValueError("%s has no data rows" % path)
    needed = {"token_id", "token_symbol", "masked_targets", "correct"}
    missing = needed - set(raw[0])
    if missing:
        raise ValueError("%s is missing column(s) %s (have %s)"
                         % (path, sorted(missing), sorted(raw[0])))
    rows, problems = [], []
    total_targets = total_correct = 0
    for r in raw:
        n = int(r["masked_targets"])
        c = int(r["correct"])
        if n < 0 or c < 0 or c > n:
            problems.append("token %s: correct=%d is not within 0..masked_targets=%d"
                            % (r["token_symbol"], c, n))
        is_el, reason = classify_token(r["token_symbol"])
        rows.append({
            "token_id": int(r["token_id"]),
            "token_symbol": (r["token_symbol"] or "").strip(),
            "masked_targets": n,
            "correct": c,
            "accuracy": (c / n) if n else None,
            "status": "ok" if n else "unavailable (no masked targets in this split)",
            "is_element": is_el,
            "exclusion_reason": None if is_el else reason,
            "recorded_accuracy": r.get("accuracy") or None,
            "recorded_target_fraction": r.get("target_fraction") or None,
        })
        total_targets += n
        total_correct += c
    for row in rows:
        row["target_fraction"] = (row["masked_targets"] / total_targets) if total_targets else None
        rec = row["recorded_accuracy"]
        if rec not in (None, "") and row["accuracy"] is not None:
            if abs(float(rec) - row["accuracy"]) > 1e-9:
                problems.append("token %s: recorded accuracy %s != correct/masked_targets %.12f"
                                % (row["token_symbol"], rec, row["accuracy"]))
    summary = {}
    sp = eval_dir / "evaluation_summary.json"
    if sp.is_file():
        with open(sp, encoding="utf-8") as fh:
            summary = json.load(fh)
        if summary.get("masked_tokens") not in (None, total_targets):
            problems.append("evaluation_summary.json masked_tokens=%s but the per-element table "
                            "sums to %d" % (summary.get("masked_tokens"), total_targets))
        if summary.get("masked_token_hits") not in (None, total_correct):
            problems.append("evaluation_summary.json masked_token_hits=%s but the per-element "
                            "table sums to %d" % (summary.get("masked_token_hits"), total_correct))
    return {
        "eval_dir": str(eval_dir),
        "csv": str(path),
        "csv_sha256": sha256_file(path),
        "rows": rows,
        "total_masked_targets": total_targets,
        "total_correct": total_correct,
        "problems": problems,
        "recorded_summary": {
            "status": summary.get("status"),
            "n_molecules": summary.get("n_molecules"),
            "batch_size_molecules": summary.get("batch_size_molecules"),
            "masked_atom_accuracy": summary.get("masked_atom_accuracy"),
            "masked_atom_majority_class_baseline_accuracy":
                summary.get("masked_atom_majority_class_baseline_accuracy"),
            "masked_atom_majority_class_token_id": summary.get("masked_atom_majority_class_token_id"),
            "checkpoint": summary.get("checkpoint"),
            "checkpoint_sha256": summary.get("checkpoint_sha256"),
            "manifest_sha256": summary.get("manifest_sha256"),
        },
    }


def macro_average(rows, include_symbols):
    """Unweighted mean over the given symbols, skipping zero-support classes."""
    scored, unavailable = [], []
    for row in rows:
        if row["token_symbol"] not in include_symbols:
            continue
        if row["accuracy"] is None:
            unavailable.append(row["token_symbol"])
        else:
            scored.append((row["token_symbol"], row["accuracy"]))
    return {
        "macro_accuracy": (sum(a for _, a in scored) / len(scored)) if scored else None,
        "n_elements_averaged": len(scored),
        "elements_averaged": sorted(s for s, _ in scored),
        "elements_unavailable_zero_support": sorted(unavailable),
        "per_element_accuracy": {s: a for s, a in sorted(scored)},
    }


def majority_baseline(split, majority_symbol, include_symbols=None):
    """Training-defined constant predictor, evaluated on this split."""
    rows = split["rows"]
    total = split["total_masked_targets"]
    maj = next((r for r in rows if r["token_symbol"] == majority_symbol), None)
    micro = (maj["masked_targets"] / total) if (maj and total) else 0.0
    out = {"majority_class_symbol": majority_symbol,
           "majority_class_support_in_this_split": maj["masked_targets"] if maj else 0,
           "micro_baseline_accuracy": micro}
    if include_symbols is not None:
        scored = [r["token_symbol"] for r in rows
                  if r["token_symbol"] in include_symbols and r["accuracy"] is not None]
        k = len(scored)
        out["macro_baseline_accuracy"] = ((1.0 / k) if (k and majority_symbol in scored) else
                                          (0.0 if k else None))
        out["macro_baseline_k"] = k
    return out


def analyse(train, validation, min_support):
    train_rows = train["rows"]
    elements_train = {r["token_symbol"] for r in train_rows if r["is_element"]}
    excluded = [{"token_symbol": r["token_symbol"], "token_id": r["token_id"],
                 "masked_targets": r["masked_targets"], "reason": r["exclusion_reason"]}
                for r in train_rows if not r["is_element"]]

    # majority class from TRAINING labels only
    maj_row = max((r for r in train_rows if r["masked_targets"] > 0),
                  key=lambda r: r["masked_targets"], default=None)
    majority_symbol = maj_row["token_symbol"] if maj_row else None

    frozen = sorted(r["token_symbol"] for r in train_rows
                    if r["is_element"] and r["masked_targets"] >= min_support)

    result = {
        "schema": SCHEMA_VERSION,
        "generated_utc": utc_now(),
        "policy": {
            "frequent_element_criterion": "masked-target support in the TRAINING split only "
                                          "(frequency, never accuracy)",
            "min_support": min_support,
            "min_support_provenance": "provisional choice recorded during review; see "
                                      "sensitivity_min_support for 20/100/500/1000",
            "frozen_on": "training split; the same element set is applied to validation",
            "zero_support_handling": "reported as accuracy null / status 'unavailable'; never "
                                     "scored 0% or 100% and never averaged",
            "special_token_exclusion_rule":
                "excluded from element averages when token_symbol is a dictionary special token "
                "(%s) or is not an IUPAC element symbol; every excluded row is listed with its "
                "support" % " ".join(sorted(SPECIAL_TOKENS)),
            "baseline": "constant predictor answering the most frequent TRAINING masked-target "
                        "class; micro baseline = that class's share of this split, macro baseline "
                        "= 1/K if that class is in the averaged set else 0",
            "frequent_subset_status": "SUPPLEMENTARY evidence. It does NOT replace the all-element "
                                      "macro average and does NOT show that every frequent element "
                                      "is better predicted than every rare element.",
        },
        "majority_class_from_training": {
            "token_symbol": majority_symbol,
            "token_id": maj_row["token_id"] if maj_row else None,
            "masked_targets_in_training": maj_row["masked_targets"] if maj_row else None,
        },
        "frozen_frequent_element_set": {
            "min_support": min_support,
            "elements": frozen,
            "n_elements": len(frozen),
            "training_support": {r["token_symbol"]: r["masked_targets"] for r in train_rows
                                 if r["token_symbol"] in frozen},
            "elements_excluded_by_support":
                sorted((r["token_symbol"], r["masked_targets"]) for r in train_rows
                       if r["is_element"] and r["masked_targets"] < min_support),
        },
        "non_element_rows_excluded_from_element_analysis": excluded,
        "splits": {},
        "input_problems": {"train": train["problems"], "validation": validation["problems"]},
    }

    for name, split in (("train", train), ("validation", validation)):
        rows = split["rows"]
        total = split["total_masked_targets"]
        correct = split["total_correct"]
        el_rows = [r for r in rows if r["is_element"]]
        el_total = sum(r["masked_targets"] for r in el_rows)
        el_correct = sum(r["correct"] for r in el_rows)
        observed = {r["token_symbol"] for r in el_rows if r["masked_targets"] > 0}

        all_macro = macro_average(rows, observed)
        frozen_macro = macro_average(rows, set(frozen))
        unsupported = [s for s in frozen
                       if not any(r["token_symbol"] == s and r["masked_targets"] > 0 for r in rows)]
        novel = sorted(observed - set(elements_train))

        split_out = {
            "eval_dir": split["eval_dir"],
            "atom_csv": split["csv"],
            "atom_csv_sha256": split["csv_sha256"],
            "recorded_summary": split["recorded_summary"],
            "totals": {"masked_targets": total, "correct": correct,
                       "masked_targets_elements_only": el_total,
                       "correct_elements_only": el_correct},
            "micro": {
                "accuracy": (correct / total) if total else None,
                "definition": "total correct / total masked targets, every row (the ORIGINAL number)",
                "matches_recorded_masked_atom_accuracy":
                    (split["recorded_summary"].get("masked_atom_accuracy") is not None
                     and total > 0
                     and abs(float(split["recorded_summary"]["masked_atom_accuracy"])
                             - correct / total) < 1e-9),
            },
            "micro_elements_only": {
                "accuracy": (el_correct / el_total) if el_total else None,
                "definition": "total correct / total masked targets over element rows only "
                              "(shows the effect of the special-token rule)",
            },
            "macro_all_elements": dict(
                all_macro,
                definition="unweighted mean of per-element accuracy over EVERY element with >= 1 "
                           "masked target in this split; rare, poorly predicted atoms included"),
            "macro_frequent_elements_SUPPLEMENTARY": dict(
                frozen_macro,
                definition="unweighted mean over the frozen training-support set (min %d). "
                           "SUPPLEMENTARY, not a replacement for macro_all_elements." % min_support,
                frozen_elements_without_support_in_this_split=unsupported),
            "baselines": {
                "micro": majority_baseline(split, majority_symbol),
                "macro_all_elements": majority_baseline(split, majority_symbol, observed),
                "macro_frequent_elements": majority_baseline(split, majority_symbol, set(frozen)),
            },
            "flags": [],
        }
        if unsupported:
            split_out["flags"].append(
                "frozen frequent element(s) %s have NO masked targets in this split: reported as "
                "unavailable, excluded from the subset macro average, never scored 0%%/100%%"
                % ", ".join(unsupported))
        if novel:
            split_out["flags"].append(
                "element(s) %s appear in this split but not in the training table: present in the "
                "all-element macro average for this split only" % ", ".join(novel))
        result["splits"][name] = split_out

    # sensitivity over the min-support choice
    sens = []
    for support in sorted(set(SENSITIVITY_SUPPORTS) | {min_support}):
        incl = sorted(r["token_symbol"] for r in train_rows
                      if r["is_element"] and r["masked_targets"] >= support)
        row = {"min_support": support, "n_elements": len(incl), "elements": incl,
               "elements_excluded":
                   sorted(r["token_symbol"] for r in train_rows
                          if r["is_element"] and r["masked_targets"] < support),
               "is_default": support == min_support}
        for name, split in (("train", train), ("validation", validation)):
            m = macro_average(split["rows"], set(incl))
            row["%s_macro_accuracy" % name] = m["macro_accuracy"]
            row["%s_n_averaged" % name] = m["n_elements_averaged"]
            row["%s_unavailable" % name] = m["elements_unavailable_zero_support"]
            row["%s_macro_baseline" % name] = majority_baseline(
                split, majority_symbol, set(incl)).get("macro_baseline_accuracy")
        sens.append(row)
    result["sensitivity_min_support"] = sens
    return result


PER_ELEMENT_FIELDS = ["split", "token_id", "token_symbol", "masked_targets", "correct", "accuracy",
                      "target_fraction", "status", "is_element", "exclusion_reason",
                      "in_frozen_frequent_set", "training_support"]
SENS_FIELDS = ["min_support", "is_default", "n_elements", "elements", "elements_excluded",
               "train_macro_accuracy", "train_n_averaged", "train_macro_baseline",
               "train_unavailable", "validation_macro_accuracy", "validation_n_averaged",
               "validation_macro_baseline", "validation_unavailable"]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True, type=Path,
                   help="training 10K evaluation folder (train_10k_batch8)")
    p.add_argument("--validation", required=True, type=Path,
                   help="validation 10K evaluation folder (full_10k_batch8)")
    p.add_argument("--out", required=True, type=Path, help="NEW output folder")
    p.add_argument("--min-support", type=int, default=500,
                   help="minimum TRAINING masked-target count for the frequent-element subset")
    p.add_argument("--force", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()) and not args.force:
        raise SystemExit("ERROR: %s exists and is not empty; use a new --out or --force" % out)
    out.mkdir(parents=True, exist_ok=True)

    train = load_atom_table(args.train)
    validation = load_atom_table(args.validation)
    result = analyse(train, validation, args.min_support)
    result["environment"] = {"python": sys.version.split()[0], "platform": platform.platform(),
                             "script": str(Path(__file__).resolve()),
                             "script_sha256": sha256_file(Path(__file__).resolve())}

    frozen = set(result["frozen_frequent_element_set"]["elements"])
    train_support = {r["token_symbol"]: r["masked_targets"] for r in train["rows"]}
    per_element = []
    for name, split in (("train", train), ("validation", validation)):
        for row in sorted(split["rows"], key=lambda r: (-r["masked_targets"], r["token_symbol"])):
            per_element.append(dict(row, split=name,
                                    in_frozen_frequent_set=row["token_symbol"] in frozen,
                                    training_support=train_support.get(row["token_symbol"], 0)))
    write_csv(out / "per_element_accuracy.csv", per_element, PER_ELEMENT_FIELDS)
    write_csv(out / "sensitivity_min_support.csv", result["sensitivity_min_support"], SENS_FIELDS)
    write_json(out / "atom_reconstruction_averages.json", result)

    for name in ("train", "validation"):
        s = result["splits"][name]
        print("%-11s micro %-9s | macro(all %d el) %-9s | macro(frequent %d el) %-9s | "
              "micro baseline %-9s"
              % (name,
                 fmt(s["micro"]["accuracy"]),
                 s["macro_all_elements"]["n_elements_averaged"],
                 fmt(s["macro_all_elements"]["macro_accuracy"]),
                 s["macro_frequent_elements_SUPPLEMENTARY"]["n_elements_averaged"],
                 fmt(s["macro_frequent_elements_SUPPLEMENTARY"]["macro_accuracy"]),
                 fmt(s["baselines"]["micro"]["micro_baseline_accuracy"])))
        for flag in s["flags"]:
            print("   FLAG: %s" % flag)
    problems = result["input_problems"]["train"] + result["input_problems"]["validation"]
    for p in problems:
        print("   INPUT PROBLEM: %s" % p, file=sys.stderr)
    print("\nWrote %s" % (out / "atom_reconstruction_averages.json"))
    return 1 if problems else 0


def fmt(x):
    return "n/a" if x is None else "%.4f%%" % (100 * x)


if __name__ == "__main__":
    raise SystemExit(main())

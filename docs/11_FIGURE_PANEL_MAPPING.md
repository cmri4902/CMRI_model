# Figure 1 — old-to-new panel and file mapping

Source of the revision: `CMRI_Model_PI_composite_figures_v3.ipynb`, cell 3.
The v3 notebook and every figure it produced are **unchanged**.

## Panels

| Panel | v3 | PI revision | Why |
|---|---|---|---|
| **a** | micro accuracy + majority-class baseline, 2 bars per split | **three averages** — micro, all-element macro, frequent-element macro — each beside its own majority-class baseline | the micro average is dominated by carbon and says nothing about rare elements |
| **b** | 3D coordinate denoising | **unchanged**, same code path, same inputs | not affected by the review |
| **c** | PCA of CLS and of the contrastive projection, 2×2 | **unchanged** (descriptors read from the manifest when present, so the panel no longer needs RDKit) | not affected |
| **d** | hand-picked element list `C N O S F Cl Br I`, others dropped | **every** element with masked-target support, ordered by support, support printed above each bar, below-threshold bars in a lighter shade, zero-support shown as `n/a` | the hand-picked list hid exactly the rare atoms the reviewer asked about |
| **e** | coordinate recovery per view | **unchanged** | not affected |
| **f** | histogram of the recorded batch-8 NT-Xent, group size unlabelled | **batch-448 frozen regrouped** evaluation (22 full groups) and **batch-8 frozen** evaluation side by side, each labelled with its group size and negative count; the 144-record remainder as its own series; optional historical batch-448 **training** value as a separate series | a batch-8 contrastive loss is not comparable with the batch-448 training regime, nor with the 0.624 weighted total |

## Files

| Original | Revised |
|---|---|
| `summary_figures/cmri_model_pi_composites_v3/CMRI_Model_Figure1_general_pretraining.svg` / `.png` | `validation/figures_for_slides/01_general_pretraining/pi_revision/CMRI_Model_Figure1_general_pretraining_pi_revision.svg` / `.png` |
| `CMRI_Model_PI_composite_figures_v3.ipynb` cell 3 | `validation/scripts/figure1_revision.py` + `validation/notebooks/figures/CMRI_Model_Figure1_PI_revision.ipynb` |
| inline plotting style in the notebook | `validation/scripts/cmri_figure_style.py` |
| — | evidence tables: `validation/evidence/general/pi_revision/panel_{a,b,c,d,e,f}_*.csv` |
| — | provenance: `validation/evidence/general/pi_revision/figure1_revision_provenance.json` |

The stem keeps the original name as a prefix
(`CMRI_Model_Figure1_general_pretraining` + `_pi_revision`) so the revision is
discoverable from the original, and the two never overwrite each other.

Logic lives in a **tested script**, not in notebook cells, so the figure is
reproducible by one command and its behaviour is covered by 14 tests.

## Typography and vector policy

* `svg.fonttype = 'none'` — labels stay editable `<text>`, **never** converted
  to glyph paths.
* Vector panels are **not** rasterised; the provenance file asserts no
  embedded `data:image/png` in the SVG.
* Font: **Arial**, with an approved metric-compatible fallback
  (Liberation Sans, Helvetica, Nimbus Sans, DejaVu Sans). The font actually
  used is recorded, because label widths differ slightly between fonts.
* Sizes and palette carried over from v3 unchanged: 11 pt body, 12 pt panel
  titles, 15 pt bold panel letters, 18 pt bold suptitle, the warm palette and
  the `cmri_warm_high_bright` colormap, top/right spines off.

Verified by `test_svg_labels_stay_editable_text` and
`test_sizes_match_the_v3_style`.

## Labels that must travel with these panels

* Batch-448 numbers are a **frozen regrouped evaluation** of one fixed
  checkpoint on a fixed held-out manifest in manifest order — not the
  historical training trajectory, not the exact training batch composition.
* The three series in panel f are different quantities. Never compare across
  columns, and never against the **0.624 total weighted** validation loss.
* The frequent-element subset in panels a and d is **supplementary**. It does
  not show that every frequent element is better predicted than every rare one.
* A panel that says an input was not provided is a **missing input**, not a
  result.

## Figure index

`validation/figures_for_slides/FIGURE_INDEX.csv` is extended by
`validation/scripts/update_figure_index.py`, which **keeps every historical
row verbatim** (including recorded `/mnt/home/...` paths that no longer
resolve — the index records provenance, not live paths), appends new rows, and
**reports** rather than deletes a listed figure that is missing from disk.

```bash
python validation/scripts/update_figure_index.py \
  --figures-root validation/figures_for_slides --check   # report only
```

"""CMRI_model — NumPy reference for the HEART/LUMI NT-Xent contrastive objective.

WHY THIS FILE EXISTS
--------------------
The training criterion lives in
`heart-molecular-pretraining/model/unimol/losses/unimol_contrastive.py`
(class `NT_Xent`, registered loss `unimol_contrastive`). It needs PyTorch, a
GPU-sized batch and a live model forward pass. The 10K frozen evaluations
already stored the *projected, L2-normalised* view embeddings on disk
(`projected_view0.npy`, `projected_view1.npy`), so the contrastive objective
can be recomputed on CPU from those arrays alone, at ANY contrastive group
size, without re-running inference.

This module is a transcription of that criterion, not a new objective:

    z     = concat(z_i, z_j)                       # (2B, D)
    sim   = cosine(z, z) / temperature             # (2B, 2B)
    pos   = [diag(sim, +B), diag(sim, -B)]         # (2B, 1)
    neg   = sim[mask]                              # (2B, 2B-2)
            mask: self excluded, paired positive excluded
    loss  = CrossEntropy(cat(pos, neg), labels=0, reduction='sum') / (2B)

with `temperature = 0.1` and `world_size = 1` (single GPU; the historical H200
runs used `n_gpu=1`, so `2 * batch_size * world_size == 2 * batch_size`).

Numerical notes
---------------
* Row loss is computed as `logsumexp([pos, negs]) - pos`, which is exactly
  `CrossEntropyLoss` on those logits with label 0, evaluated with the stable
  log-sum-exp trick rather than by exponentiating raw logits (`1/T = 10`, so
  raw logits reach +10 and naive exp() loses precision).
* No `N x N x D` broadcast is ever materialised. `nn.CosineSimilarity(dim=2)`
  applied to `z.unsqueeze(1), z.unsqueeze(0)` is mathematically identical to
  `zhat @ zhat.T` for L2-normalised rows, so the similarity matrix is one
  matmul. For B = 448 the matrix is 896 x 896 (6.4 MB in float64).
* Rows are processed in chunks so the same code can also be used for global
  10,000-row retrieval diagnostics.
* Everything is float64 internally. The historical training numbers came from
  fp16 forward passes reduced in float32, so exact bit-agreement is not
  expected; `reproduce_recorded_batches()` reports the observed tolerance
  instead of asserting one.

NEGATIVE DEFINITIONS (these are different quantities; never mix them)
--------------------------------------------------------------------
* ``ntxent_negative_*``   — the objective's negatives: for each of the 2B
  anchors, the 2B-2 other views (both within-view and cross-view), i.e. 894
  per anchor at B = 448. This is what the loss optimises.
* ``cross_view_offdiag_*`` — the mean of the off-diagonal of ``z0 @ z1.T``
  only (B^2 - B values). This is what the historical batch-8 evaluator wrote
  to `objective_batches.csv` as `negative_projection_cosine`. It is a strict
  subset of the objective's negatives.

IDENTITY / FALSE-NEGATIVE CAVEAT
--------------------------------
NT-Xent treats every non-paired view as a negative, including views of a
molecule that is a duplicate (or a stereo/protonation variant) of the anchor.
Those are false negatives. The reproduction here deliberately keeps the
original negative policy. `identity_aware_ntxent()` is an OPTIONAL, separately
labelled diagnostic that masks same-identity rows; it is not the objective and
must never be reported as "the" contrastive loss.

CPU only. Reads .npy arrays. Writes nothing.
"""

from __future__ import annotations

import numpy as np

TEMPERATURE = 0.1
"""Temperature of the historical criterion (`NT_Xent(temperature=0.1)`)."""

__all__ = [
    "TEMPERATURE",
    "l2_normalise",
    "ntxent_group",
    "cross_view_retrieval",
    "identity_aware_ntxent",
    "group_indices",
]


def l2_normalise(z, *, atol=1e-6):
    """Return row-wise L2-normalised float64 copy of ``z``.

    The model already applies ``F.normalize`` to the projector output, so the
    stored arrays should have unit rows; this re-normalises defensively (fp16
    round-trips leave norms at 1 +/- 1e-3) and refuses zero/non-finite rows,
    which would make cosine similarity undefined.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError("expected a 2-D (n, d) array, got shape %r" % (z.shape,))
    if not np.isfinite(z).all():
        bad = int((~np.isfinite(z)).any(axis=1).sum())
        raise ValueError("%d row(s) contain NaN/Inf; refusing to compute cosine similarity" % bad)
    norms = np.linalg.norm(z, axis=1)
    if np.any(norms <= atol):
        raise ValueError("%d row(s) have L2 norm <= %g; cosine similarity is undefined"
                         % (int((norms <= atol).sum()), atol))
    return z / norms[:, None]


def _logsumexp_rows(logits):
    m = logits.max(axis=1, keepdims=True)
    return (m[:, 0] + np.log(np.exp(logits - m).sum(axis=1)))


def ntxent_group(z0, z1, *, temperature=TEMPERATURE, chunk_rows=4096,
                 return_per_anchor=False):
    """NT-Xent for ONE contrastive group, exactly as the training criterion.

    Parameters
    ----------
    z0, z1 : (B, D) arrays
        Projected view-0 / view-1 embeddings of the SAME B molecules, in the
        same row order. ``z0[k]`` and ``z1[k]`` are the positive pair.
    temperature : float
        0.1 for every HEART/CMRI_model run audited so far.
    chunk_rows : int
        Rows of the 2B x 2B similarity matrix handled at a time.
    return_per_anchor : bool
        Also return the per-anchor loss vector (length 2B), ordered
        [view-0 anchors, view-1 anchors].

    Returns
    -------
    dict with keys:
        ``loss``                       NT-Xent of this group (the objective)
        ``n_molecules``                B
        ``n_views``                    2B
        ``n_negatives_per_anchor``     2B - 2
        ``positive_cosine_mean/std/min/max``
        ``ntxent_negative_cosine_mean/std/max``   objective's negative set
        ``ntxent_negative_cosine_p99``
        ``cross_view_offdiag_cosine_mean/std/max``  historical evaluator's set
        ``per_anchor_loss``            only if ``return_per_anchor``
    """
    z0 = l2_normalise(z0)
    z1 = l2_normalise(z1)
    if z0.shape != z1.shape:
        raise ValueError("view arrays disagree: %r vs %r" % (z0.shape, z1.shape))
    b = z0.shape[0]
    if b < 2:
        raise ValueError("a contrastive group needs at least 2 molecules (got %d): "
                         "with B=1 there is no negative" % b)
    z = np.concatenate([z0, z1], axis=0)          # (2B, D), view-0 block first
    n = 2 * b
    inv_t = 1.0 / float(temperature)

    total = 0.0
    per_anchor = np.empty(n, dtype=np.float64) if return_per_anchor else None
    neg_sum = 0.0
    neg_sq = 0.0
    neg_max = -np.inf
    neg_count = 0
    neg_sample = []                                # for a p99 without holding 2B*(2B-2)
    rng = np.random.default_rng(0)

    for start in range(0, n, int(chunk_rows)):
        stop = min(start + int(chunk_rows), n)
        rows = np.arange(start, stop)
        sim = (z[start:stop] @ z.T) * inv_t        # (chunk, 2B), cosine / T
        # positive partner of anchor r is r+b (view-0 anchors) or r-b (view-1)
        partner = np.where(rows < b, rows + b, rows - b)
        pos = sim[np.arange(stop - start), partner]
        # mask out self and the paired positive -> the objective's negatives
        work = sim.copy()
        work[np.arange(stop - start), rows] = -np.inf
        work[np.arange(stop - start), partner] = -np.inf
        keep = np.isfinite(work)
        negs = work[keep].reshape(stop - start, n - 2)
        logits = np.concatenate([pos[:, None], negs], axis=1)
        row_loss = _logsumexp_rows(logits) - pos
        total += float(row_loss.sum())
        if per_anchor is not None:
            per_anchor[start:stop] = row_loss
        neg_cos = negs * float(temperature)        # back to cosine units
        neg_sum += float(neg_cos.sum())
        neg_sq += float((neg_cos ** 2).sum())
        neg_max = max(neg_max, float(neg_cos.max()))
        neg_count += neg_cos.size
        take = min(200_000, neg_cos.size)
        flat = neg_cos.ravel()
        neg_sample.append(flat if take == flat.size
                          else flat[rng.choice(flat.size, take, replace=False)])

    pos_cos = np.einsum("ij,ij->i", z0, z1)        # (B,) cosine of each positive pair
    neg_mean = neg_sum / neg_count
    neg_var = max(0.0, neg_sq / neg_count - neg_mean ** 2)
    cross = z0 @ z1.T
    off = ~np.eye(b, dtype=bool)
    cross_off = cross[off]

    out = {
        "loss": total / n,                         # criterion: sum / (2 * B * world_size)
        "n_molecules": int(b),
        "n_views": int(n),
        "n_negatives_per_anchor": int(n - 2),
        "temperature": float(temperature),
        "positive_cosine_mean": float(pos_cos.mean()),
        "positive_cosine_std": float(pos_cos.std(ddof=0)),
        "positive_cosine_min": float(pos_cos.min()),
        "positive_cosine_max": float(pos_cos.max()),
        "ntxent_negative_cosine_mean": float(neg_mean),
        "ntxent_negative_cosine_std": float(np.sqrt(neg_var)),
        "ntxent_negative_cosine_max": float(neg_max),
        "ntxent_negative_cosine_p99": float(np.percentile(np.concatenate(neg_sample), 99)),
        "ntxent_negative_count": int(neg_count),
        "cross_view_offdiag_cosine_mean": float(cross_off.mean()),
        "cross_view_offdiag_cosine_std": float(cross_off.std(ddof=0)),
        "cross_view_offdiag_cosine_max": float(cross_off.max()),
    }
    if per_anchor is not None:
        out["per_anchor_loss"] = per_anchor
    return out


def cross_view_retrieval(z0, z1):
    """Top-1 / top-5 cross-view retrieval inside one group of B molecules.

    This is NOT NT-Xent. Each query has exactly B candidates (one positive,
    B-1 distractors) drawn from the other view only, so at B = 448 chance is
    1/448; the NT-Xent anchor instead sees 2B-2 = 894 negatives from both
    views. Reported separately on purpose.
    """
    z0 = l2_normalise(z0)
    z1 = l2_normalise(z1)
    b = z0.shape[0]
    sim = z0 @ z1.T
    truth = np.arange(b)
    top1_01 = float((sim.argmax(axis=1) == truth).mean())
    top1_10 = float((sim.argmax(axis=0) == truth).mean())
    k = min(5, b)
    # rank of the positive within each row / column
    rank01 = (sim > sim[truth, truth][:, None]).sum(axis=1)
    rank10 = (sim > sim[truth, truth][None, :]).sum(axis=0)
    return {
        "n_candidates": int(b),
        "chance_top1": 1.0 / b,
        "top1_view0_to_view1": top1_01,
        "top1_view1_to_view0": top1_10,
        "top1_both_directions": 0.5 * (top1_01 + top1_10),
        "top%d_view0_to_view1" % k: float((rank01 < k).mean()),
        "top%d_view1_to_view0" % k: float((rank10 < k).mean()),
        "median_rank_view0_to_view1": float(np.median(rank01) + 1),
        "median_rank_view1_to_view0": float(np.median(rank10) + 1),
    }


def identity_aware_ntxent(z0, z1, identities, *, temperature=TEMPERATURE):
    """OPTIONAL diagnostic: NT-Xent with same-identity views removed from the
    negative set.

    NOT the training objective and NOT a reproduction of it. Duplicated or
    stereo/protonation-variant molecules inside a group are false negatives
    under the real criterion; this quantifies how much of the loss they
    account for. Always label results from this function as
    "identity-aware diagnostic", never as the contrastive loss.

    ``identities`` is a length-B sequence of hashable molecular identities
    (e.g. canonical isomeric SMILES) aligned with the rows of z0/z1.
    """
    z0 = l2_normalise(z0)
    z1 = l2_normalise(z1)
    b = z0.shape[0]
    ident = np.asarray(identities, dtype=object)
    if ident.shape[0] != b:
        raise ValueError("identities has %d entries for %d molecules" % (ident.shape[0], b))
    codes = {}
    ids = np.array([codes.setdefault(v, len(codes)) for v in ident], dtype=np.int64)
    ids2 = np.concatenate([ids, ids])
    z = np.concatenate([z0, z1], axis=0)
    n = 2 * b
    sim = (z @ z.T) / float(temperature)
    rows = np.arange(n)
    partner = np.where(rows < b, rows + b, rows - b)
    pos = sim[rows, partner]
    same = ids2[:, None] == ids2[None, :]          # includes self and partner
    work = np.where(same, -np.inf, sim)
    losses = np.empty(n)
    for r in range(n):
        negs = work[r][np.isfinite(work[r])]
        logits = np.concatenate([[pos[r]], negs])
        losses[r] = _logsumexp_rows(logits[None, :])[0] - pos[r]
    n_excluded = int(same.sum() - 2 * n)           # beyond self + paired positive
    return {
        "identity_aware_loss": float(losses.mean()),
        "n_unique_identities": int(len(codes)),
        "n_duplicate_identity_pairs_excluded": max(0, n_excluded),
        "label": "identity-aware diagnostic (NOT the training objective)",
    }


def group_indices(n_records, group_size):
    """Split ``range(n_records)`` into consecutive groups of ``group_size``.

    Returns ``(full_groups, remainder)`` where ``full_groups`` is a list of
    ``(start, stop)`` pairs each exactly ``group_size`` long and ``remainder``
    is ``(start, stop)`` or ``None``. Manifest order is preserved; nothing is
    shuffled. At n = 10,000 and group 448 this gives 22 full groups
    (9,856 records) and a 144-record remainder, which the caller must report
    separately rather than averaging into the group-448 result.
    """
    if group_size < 2:
        raise ValueError("group_size must be >= 2")
    n_full = n_records // group_size
    full = [(i * group_size, (i + 1) * group_size) for i in range(n_full)]
    rest = n_full * group_size
    remainder = (rest, n_records) if rest < n_records else None
    return full, remainder

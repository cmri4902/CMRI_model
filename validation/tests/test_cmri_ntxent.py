"""CMRI_model Task 3: the NumPy NT-Xent reference and the grouping rules.

LOCAL SYNTHETIC tests. They do not touch HPC data and are not evidence that
any HPC evaluation ran. What they establish:

* the NumPy reference agrees with an INDEPENDENT naive implementation of the
  same formula (and, when torch is installed, with the original
  `nn.CrossEntropyLoss` criterion transcribed from
  model/unimol/losses/unimol_contrastive.py);
* the closed-form value for a degenerate case (all embeddings orthogonal,
  perfect positives) is reproduced to 1e-12, so the temperature, the
  normalisation by 2B and the negative count are all pinned;
* NT-Xent grows with the number of negatives -- the reason a batch-8 value
  may never be compared with a batch-448 one;
* grouping gives 22 full groups of 448 and a separate 144 remainder at
  n = 10,000, and the remainder is never averaged in;
* cross-view retrieval (448 candidates) is computed separately from NT-Xent
  (894 negatives);
* the two negative definitions differ and are both reported;
* non-finite or zero-norm rows are refused rather than silently producing a
  number.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import cmri_ntxent as N  # noqa: E402


# ------------------------------------------------------------------ references
def naive_ntxent(z0, z1, temperature=0.1):
    """Independent, deliberately literal transcription of the criterion.

    Builds the full 2N x 2N matrix, the explicit boolean mask of
    `NT_Xent.mask_correlated_samples`, and averages -log softmax over rows
    with exp() directly (no log-sum-exp trick), so it shares no code path with
    the implementation under test.
    """
    z0 = np.asarray(z0, float)
    z1 = np.asarray(z1, float)
    z0 = z0 / np.linalg.norm(z0, axis=1, keepdims=True)
    z1 = z1 / np.linalg.norm(z1, axis=1, keepdims=True)
    b = z0.shape[0]
    z = np.concatenate([z0, z1])
    n = 2 * b
    sim = (z @ z.T) / temperature
    mask = np.ones((n, n), dtype=bool)
    np.fill_diagonal(mask, False)
    for i in range(b):
        mask[i, b + i] = False
        mask[b + i, i] = False
    pos = np.concatenate([np.diag(sim, b), np.diag(sim, -b)])
    total = 0.0
    for r in range(n):
        negs = sim[r][mask[r]]
        logits = np.concatenate([[pos[r]], negs])
        total += -np.log(np.exp(logits[0]) / np.exp(logits).sum())
    return total / n


def rand_views(b, d=16, *, seed=0, noise=0.05):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(b, d))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    z1 = base + noise * rng.normal(size=(b, d))
    z1 /= np.linalg.norm(z1, axis=1, keepdims=True)
    return base, z1


# ------------------------------------------------------------------ correctness
@pytest.mark.parametrize("b", [2, 3, 8, 32, 64])
def test_matches_an_independent_implementation(b):
    z0, z1 = rand_views(b, seed=b)
    assert N.ntxent_group(z0, z1)["loss"] == pytest.approx(naive_ntxent(z0, z1), rel=1e-11)


def test_matches_the_original_torch_criterion_when_torch_is_available():
    torch = pytest.importorskip("torch", reason="torch is not installed on this host")
    import torch.nn as nn

    class NT_Xent(nn.Module):
        """Verbatim maths of model/unimol/losses/unimol_contrastive.py::NT_Xent."""

        def __init__(self, temperature=0.1):
            super().__init__()
            self.temperature = temperature
            self.criterion = nn.CrossEntropyLoss(reduction="sum")
            self.similarity_f = nn.CosineSimilarity(dim=2)

        def forward(self, z_i, z_j):
            b = z_i.size(0)
            n = 2 * b
            z = torch.cat((z_i, z_j), dim=0)
            sim = self.similarity_f(z.unsqueeze(1), z.unsqueeze(0)) / self.temperature
            mask = torch.ones((n, n), dtype=bool).fill_diagonal_(0)
            for i in range(b):
                mask[i, b + i] = 0
                mask[b + i, i] = 0
            pos = torch.cat((torch.diag(sim, b), torch.diag(sim, -b)), dim=0).reshape(n, 1)
            neg = sim[mask].reshape(n, -1)
            logits = torch.cat((pos, neg), dim=1)
            return self.criterion(logits, torch.zeros(n).long()) / n

    for b in (2, 8, 64):
        z0, z1 = rand_views(b, seed=100 + b)
        expected = float(NT_Xent()(torch.tensor(z0, dtype=torch.float64),
                                  torch.tensor(z1, dtype=torch.float64)))
        assert N.ntxent_group(z0, z1)["loss"] == pytest.approx(expected, rel=1e-10)


def test_closed_form_for_orthogonal_negatives_and_perfect_positives():
    """Pins temperature, the 1/(2B) normalisation and the 2B-2 negative count.

    With B one-hot pairs (z0 == z1, all orthogonal to each other) every anchor
    has positive cosine 1 and 2B-2 negatives of cosine 0, so

        loss = log(exp(1/T) + (2B-2)) - 1/T
    """
    for b in (2, 5, 16):
        eye = np.eye(b)
        out = N.ntxent_group(eye, eye.copy(), temperature=0.1)
        expected = np.log(np.exp(10.0) + (2 * b - 2)) - 10.0
        assert out["loss"] == pytest.approx(expected, abs=1e-12)
        assert out["n_negatives_per_anchor"] == 2 * b - 2
        assert out["positive_cosine_mean"] == pytest.approx(1.0, abs=1e-12)
        assert out["ntxent_negative_cosine_mean"] == pytest.approx(0.0, abs=1e-12)


def test_group_448_has_894_negatives_and_group_8_has_14():
    z0, z1 = rand_views(448, seed=7)
    assert N.ntxent_group(z0, z1)["n_negatives_per_anchor"] == 894
    assert N.ntxent_group(z0[:8], z1[:8])["n_negatives_per_anchor"] == 14


def test_ntxent_increases_with_the_number_of_negatives():
    """Why a batch-8 contrastive loss may NOT be compared with batch-448."""
    z0, z1 = rand_views(512, d=32, seed=11, noise=0.2)
    losses = [N.ntxent_group(z0[:b], z1[:b])["loss"] for b in (8, 32, 128, 448)]
    assert losses == sorted(losses), losses
    assert losses[-1] > losses[0]


def test_chunking_does_not_change_the_result():
    z0, z1 = rand_views(200, seed=3)
    full = N.ntxent_group(z0, z1, chunk_rows=10_000)["loss"]
    for chunk in (1, 7, 64, 399):
        assert N.ntxent_group(z0, z1, chunk_rows=chunk)["loss"] == pytest.approx(full, rel=1e-12)


def test_per_anchor_losses_average_to_the_group_loss():
    z0, z1 = rand_views(20, seed=5)
    out = N.ntxent_group(z0, z1, return_per_anchor=True)
    assert out["per_anchor_loss"].shape == (40,)
    assert out["per_anchor_loss"].mean() == pytest.approx(out["loss"], rel=1e-12)


def test_is_stable_at_extreme_logits():
    """1/T = 10 and identical rows: a naive exp() would overflow to inf."""
    b = 16
    z = np.tile(np.eye(1, 8), (b, 1)) + 0.0
    z = np.repeat(np.eye(8)[:1], b, axis=0)
    out = N.ntxent_group(z, z.copy())
    assert np.isfinite(out["loss"])
    # every view identical -> positive is indistinguishable from the negatives
    assert out["loss"] == pytest.approx(np.log(2 * b - 1), abs=1e-9)


# ------------------------------------------------------- negative definitions
def test_the_two_negative_definitions_are_different_and_both_reported():
    z0, z1 = rand_views(64, seed=13, noise=0.3)
    out = N.ntxent_group(z0, z1)
    assert "ntxent_negative_cosine_mean" in out
    assert "cross_view_offdiag_cosine_mean" in out
    # the objective's set has (2B)(2B-2) members, the historical one B^2-B
    assert out["ntxent_negative_count"] == 2 * 64 * (2 * 64 - 2)
    assert out["ntxent_negative_cosine_mean"] != out["cross_view_offdiag_cosine_mean"]


def test_cross_view_offdiag_matches_a_direct_computation():
    z0, z1 = rand_views(32, seed=17)
    a = z0 / np.linalg.norm(z0, axis=1, keepdims=True)
    b = z1 / np.linalg.norm(z1, axis=1, keepdims=True)
    sim = a @ b.T
    expected = sim[~np.eye(32, dtype=bool)].mean()
    assert N.ntxent_group(z0, z1)["cross_view_offdiag_cosine_mean"] == pytest.approx(expected,
                                                                                     rel=1e-12)


# ------------------------------------------------------------------- retrieval
def test_retrieval_is_separate_from_ntxent_and_uses_b_candidates():
    z0, z1 = rand_views(448, seed=19, noise=0.02)
    ret = N.cross_view_retrieval(z0, z1)
    assert ret["n_candidates"] == 448
    assert ret["chance_top1"] == pytest.approx(1 / 448)
    assert ret["top1_view0_to_view1"] == pytest.approx(1.0)
    assert ret["top5_view0_to_view1"] >= ret["top1_view0_to_view1"]
    assert ret["median_rank_view0_to_view1"] == pytest.approx(1.0)


def test_retrieval_directions_can_differ():
    rng = np.random.default_rng(23)
    b, d = 40, 8
    z0 = rng.normal(size=(b, d))
    z1 = rng.normal(size=(b, d))             # unrelated views: near-chance
    ret = N.cross_view_retrieval(z0, z1)
    assert 0.0 <= ret["top1_view0_to_view1"] <= 1.0
    assert 0.0 <= ret["top1_view1_to_view0"] <= 1.0
    assert ret["top1_both_directions"] == pytest.approx(
        0.5 * (ret["top1_view0_to_view1"] + ret["top1_view1_to_view0"]))


# -------------------------------------------------------------------- grouping
def test_ten_thousand_records_give_22_groups_of_448_and_a_144_remainder():
    full, remainder = N.group_indices(10_000, 448)
    assert len(full) == 22
    assert all(stop - start == 448 for start, stop in full)
    assert full[0] == (0, 448) and full[-1] == (9408, 9856)
    assert remainder == (9856, 10_000)
    assert remainder[1] - remainder[0] == 144


@pytest.mark.parametrize("n, size, n_full, rest", [
    (1000, 448, 2, 104),        # the A/B notebook's N_EVAL = 1000
    (9856, 448, 22, 0),
    (448, 448, 1, 0),
    (447, 448, 0, 447),
    (10_000, 8, 1250, 0),       # the historical batch-8 evaluation
])
def test_grouping_counts(n, size, n_full, rest):
    full, remainder = N.group_indices(n, size)
    assert len(full) == n_full
    assert (0 if remainder is None else remainder[1] - remainder[0]) == rest


def test_grouping_preserves_manifest_order():
    full, _ = N.group_indices(900, 448)
    assert [s for s, _ in full] == [0, 448]


def test_group_size_must_allow_a_negative():
    with pytest.raises(ValueError):
        N.group_indices(10, 1)
    with pytest.raises(ValueError, match="at least 2 molecules"):
        N.ntxent_group(np.eye(1, 4), np.eye(1, 4))


# ------------------------------------------------------------------- refusals
def test_non_finite_rows_are_refused():
    z0, z1 = rand_views(8, seed=29)
    bad = z0.copy()
    bad[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        N.ntxent_group(bad, z1)
    bad = z1.copy()
    bad[5, 2] = np.inf
    with pytest.raises(ValueError, match="NaN/Inf"):
        N.ntxent_group(z0, bad)


def test_zero_norm_rows_are_refused():
    z0, z1 = rand_views(8, seed=31)
    bad = z0.copy()
    bad[2] = 0.0
    with pytest.raises(ValueError, match="cosine similarity is undefined"):
        N.ntxent_group(bad, z1)


def test_mismatched_view_shapes_are_refused():
    z0, z1 = rand_views(8, seed=37)
    with pytest.raises(ValueError, match="view arrays disagree"):
        N.ntxent_group(z0, z1[:7])


def test_one_dimensional_input_is_refused():
    with pytest.raises(ValueError, match="2-D"):
        N.l2_normalise(np.ones(5))


def test_normalisation_is_idempotent_and_cosine_invariant_to_scale():
    z0, z1 = rand_views(16, seed=41)
    scaled = N.ntxent_group(3.7 * z0, 0.2 * z1)["loss"]
    assert scaled == pytest.approx(N.ntxent_group(z0, z1)["loss"], rel=1e-12)


# -------------------------------------------------- identity-aware diagnostic
def test_identity_aware_diagnostic_is_labelled_and_drops_false_negatives():
    """Duplicated molecules are false negatives; the diagnostic quantifies them."""
    z0, z1 = rand_views(10, seed=43, noise=0.01)
    # make rows 0 and 1 the same identity with the same embedding
    z0[1] = z0[0]
    z1[1] = z1[0]
    ids = ["A", "A"] + ["id%d" % i for i in range(2, 10)]
    out = N.identity_aware_ntxent(z0, z1, ids)
    assert "NOT the training objective" in out["label"]
    assert out["n_unique_identities"] == 9
    assert out["n_duplicate_identity_pairs_excluded"] > 0
    # removing a hard false negative cannot increase the loss
    assert out["identity_aware_loss"] <= N.ntxent_group(z0, z1)["loss"] + 1e-9


def test_identity_aware_matches_the_objective_when_all_identities_are_unique():
    z0, z1 = rand_views(12, seed=47)
    ids = ["id%d" % i for i in range(12)]
    out = N.identity_aware_ntxent(z0, z1, ids)
    assert out["n_duplicate_identity_pairs_excluded"] == 0
    assert out["identity_aware_loss"] == pytest.approx(N.ntxent_group(z0, z1)["loss"], rel=1e-11)


def test_identity_length_is_checked():
    z0, z1 = rand_views(6, seed=53)
    with pytest.raises(ValueError, match="identities has"):
        N.identity_aware_ntxent(z0, z1, ["a", "b"])


# ------------------------------------------- the 448 extrapolation is labelled
def test_the_448_extrapolation_is_never_presented_as_a_measurement():
    """~0.049 is an expectation from 192 molecules, not a 10K batch-448 result.

    The label has to travel with the number, because the JSON this produces is
    read by other tools and quoted by people. If the key is ever renamed to
    something that reads like a measurement, this fails.
    """
    import importlib.util
    import os

    path = os.path.join(SCRIPTS, "smoke_ntxent_h200_archive.py")
    spec = importlib.util.spec_from_file_location("cmri_smoke_archive", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rec = {"shape": [192, 512],
           "groups": [{"negatives_per_anchor": 14, "ntxent_mean_over_full_groups": 0.000772},
                      {"negatives_per_anchor": 382, "ntxent_mean_over_full_groups": 0.020849}]}
    out = module.scaling_analysis(rec, target_group=448)

    key = "extrapolated_group_448_ntxent_EXPECTATION_ONLY"
    assert key in out, sorted(out)
    assert "EXPECTATION_ONLY" in key
    assert 0.03 < out[key] < 0.07                 # the order of magnitude, nothing more
    caveat = out["extrapolation_caveat"]
    assert "NOT a batch-448 result" in caveat
    assert "evaluate_contrastive_batch448" in caveat
    assert "192" in caveat                        # names the sample it came from
    # no key may read as a plain measurement
    for name in out:
        assert not name.startswith("group_448_ntxent"), name
        assert "measured" not in name.lower(), name


def test_the_smoke_script_states_it_is_not_a_448_or_10k_result():
    import os

    source = open(os.path.join(SCRIPTS, "smoke_ntxent_h200_archive.py"),
                  encoding="utf-8").read()
    assert "NOT a batch-448 result and NOT a 10K result" in source
    assert "cannot substitute for the 10K arrays" in source or         "cannot support a 448" in source or "192 and 8 records" in source

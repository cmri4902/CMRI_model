"""CMRI_model: the source-weighted sampler that implements the 95% / 5% design.

These are LOCAL SYNTHETIC tests. They build real (tiny) LMDBs in a temp
directory and exercise `unimol/data/source_weighted_dataset.py` directly.
They prove the sampler's arithmetic, determinism, in-group uniqueness and
refusals. They do NOT touch the HPC data, do not need torch, Uni-Core or
rdkit, and are not evidence that any HPC job ran.

What is asserted
----------------
* the integer per-group schedule sums to the group size and never leaves a
  non-zero source empty;
* the realised fraction over a run equals the requested fraction exactly
  (5.000000% at 448 x 200000), validated EMPIRICALLY by counting, not by
  repeating the formula;
* 22 or 23 LNPDB molecules per group of 448, never 0 and never 24;
* within one group every source draws DISTINCT records, so no molecule is its
  own in-group contrastive negative;
* the draw depends only on (seed, source, global group index): same seed ->
  same molecules after a resume, a different seed -> different molecules;
* set_epoch() continues the schedule instead of replaying the previous epoch;
* a pool too small to fill a group without repetition is REFUSED, not
  silently down-weighted;
* a weight that is a LUMI per-epoch data weight (not summing to 1) is
  refused with a message that says so;
* reads come back byte-identical to what was written, and the 3D-prefix
  truncation never exposes a 2D fill-in slot.
"""
import os
import pickle
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_ROOT = os.path.dirname(os.path.dirname(HERE))
if MODEL_ROOT not in sys.path:
    sys.path.insert(0, MODEL_ROOT)

lmdb = pytest.importorskip("lmdb", reason="python-lmdb is required for the sampler tests")


def _load_module():
    """Import the sampler without `unimol/__init__.py` (which needs torch)."""
    import importlib.util

    path = os.path.join(MODEL_ROOT, "unimol", "data", "source_weighted_dataset.py")
    spec = importlib.util.spec_from_file_location("cmri_swd_test", path)
    mod = importlib.util.module_from_spec(spec)
    # register before exec so the classes are picklable by name (the sampler is
    # pickled into DataLoader workers in production)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


SWD = _load_module()


def make_lmdb(path, n, tag, *, slots=1, flat_tail=0):
    """n records with contiguous ASCII integer keys, `slots` coordinate slots.

    The last `flat_tail` slots are planar (z == 0), standing in for a stored
    2D fill-in conformer, so the 3D-prefix truncation can be checked.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    env = lmdb.open(path, subdir=False, map_size=64 << 20)
    try:
        with env.begin(write=True) as txn:
            for i in range(n):
                coords = []
                for s in range(slots):
                    z = 0.0 if s >= slots - flat_tail else float(s + 1)
                    coords.append(np.array([[0.0, 0.0, z], [1.0, 0.0, z]], dtype=np.float32))
                rec = {"smi": "%s-%d" % (tag, i), "atoms": ["C", "C"], "coordinates": coords}
                txn.put(str(i).encode("ascii"), pickle.dumps(rec, protocol=pickle.HIGHEST_PROTOCOL))
        env.sync()
    finally:
        env.close()
    return path


@pytest.fixture(scope="module")
def pools(tmp_path_factory):
    base = tmp_path_factory.mktemp("cmri_sources")
    return {
        # two virtual shards, so shard choice weighted by record count is exercised
        "virtual": [make_lmdb(str(base / "virtual" / "s0" / "train.lmdb"), 700, "ugi0"),
                    make_lmdb(str(base / "virtual" / "s1" / "train.lmdb"), 300, "ugi1")],
        "lnpdb": [make_lmdb(str(base / "lnpdb" / "s0" / "train.lmdb"), 120, "lnp")],
        "tiny": [make_lmdb(str(base / "tiny" / "s0" / "train.lmdb"), 5, "tiny")],
        "slots": [make_lmdb(str(base / "slots" / "s0" / "train.lmdb"), 8, "slot",
                            slots=10, flat_tail=4)],
    }


def build(pools, *, f_lnpdb=0.05, group_size=448, n_groups=50, seed=1, source="lnpdb"):
    sources = []
    if f_lnpdb > 0:
        sources.append({"name": "lnpdb", "lmdbs": pools[source], "fraction": f_lnpdb})
    sources.append({"name": "virtual_ugi", "lmdbs": pools["virtual"], "fraction": 1.0 - f_lnpdb})
    return SWD.SourceWeightedLMDBDataset(sources, group_size=group_size, n_groups=n_groups,
                                         seed=seed)


# --------------------------------------------------------------------- schedule
@pytest.mark.parametrize("group_size, fraction, expected", [
    (448, 0.05, {22, 23}),          # 22.4 -> 22 or 23; the production design
    (448, 0.10, {44, 45}),          # 44.8
    (448, 0.0025, {1, 2}),          # 1.12 -> never 0
    (100, 0.05, {5}),               # exact multiple -> one value only
    (8, 0.25, {2}),
])
def test_per_group_counts_are_the_two_integers_around_the_target(group_size, fraction, expected):
    seen = set()
    for g in range(4000):
        counts = SWD.deterministic_group_counts(g, group_size, [fraction, 1.0 - fraction])
        assert sum(counts) == group_size
        seen.add(counts[0])
    assert seen == expected


def test_cumulative_fraction_is_exact_over_the_production_run():
    """448 x 200000 at 5% must be exactly 4,480,000 presentations."""
    g, n, f = 448, 200000, 0.05
    total = 0
    for i in range(n):
        total += SWD.deterministic_group_counts(i, g, [f, 1.0 - f])[0]
    assert total == 4_480_000
    assert total == SWD.cumulative_source_total(n, g, f)
    assert total / float(n * g) == pytest.approx(0.05, abs=1e-12)


def test_empirical_fraction_matches_the_request(pools):
    ds = build(pools, n_groups=1000)
    lnpdb_i = ds.source_names.index("lnpdb")
    fractions = ds.empirical_fraction()
    assert fractions[lnpdb_i] == pytest.approx(0.05, abs=1e-6)
    assert sum(fractions) == pytest.approx(1.0, abs=1e-12)
    ds.close()


def test_mixture_counts_report_presentations_and_exposure(pools):
    ds = build(pools, n_groups=1000)
    counts = {c["name"]: c for c in ds.mixture_counts()}
    assert counts["lnpdb"]["planned_presentations_over_run"] == 1000 * 448 // 20
    assert counts["lnpdb"]["realised_fraction_over_run"] == pytest.approx(0.05, abs=1e-9)
    assert counts["virtual_ugi"]["n_unique_records"] == 1000        # 700 + 300
    # exposure arithmetic is reported, not hidden
    exp = ds.exposure_report()
    assert exp["within_group_sampling"].startswith("without replacement")
    assert "fixed training budget" in exp["between_group_sampling"].lower() \
        or "fixed" in exp["between_group_sampling"].lower()
    assert "memorisation_caveat" in exp
    ds.close()


# --------------------------------------------------------- in-group uniqueness
def test_no_molecule_repeats_inside_a_contrastive_group(pools):
    ds = build(pools, group_size=448, n_groups=30)
    for g in range(30):
        located = [ds.locate(g * 448 + s) for s in range(448)]
        assert len(set(located)) == 448, "group %d repeats a record" % g
        by_source = {}
        for si, _, _ in located:
            by_source[ds.source_names[si]] = by_source.get(ds.source_names[si], 0) + 1
        assert by_source == dict(zip(ds.source_names, ds.group_counts(g)))
        assert by_source["lnpdb"] in (22, 23)
    ds.close()


def test_group_composition_matches_source_index_of(pools):
    ds = build(pools, group_size=448, n_groups=5)
    for g in range(5):
        names = [ds.source_names[ds.source_index_of(g * 448 + s)] for s in range(448)]
        assert names.count("lnpdb") in (22, 23)
        assert len(names) == 448
    ds.close()


# ------------------------------------------------------------------ determinism
def test_same_seed_reproduces_the_same_molecules(pools):
    a = build(pools, n_groups=20, seed=1)
    b = build(pools, n_groups=20, seed=1)
    assert [a.locate(i) for i in range(3 * 448)] == [b.locate(i) for i in range(3 * 448)]
    a.close()
    b.close()


def test_a_different_seed_draws_different_molecules(pools):
    a = build(pools, n_groups=20, seed=1)
    b = build(pools, n_groups=20, seed=2)
    first_a = [a.locate(i) for i in range(448)]
    first_b = [b.locate(i) for i in range(448)]
    assert first_a != first_b
    # but the COMPOSITION is identical: only which molecules, not how many
    assert a.group_counts(0) == b.group_counts(0)
    a.close()
    b.close()


def test_draw_is_independent_of_access_order(pools):
    """A resumed job reads groups in a different order; the draw must not move."""
    ds = build(pools, n_groups=20)
    forward = {i: ds.locate(i) for i in range(5 * 448)}
    backward = {i: ds.locate(i) for i in reversed(range(5 * 448))}
    assert forward == backward
    ds.close()


def test_pickling_drops_handles_but_keeps_the_schedule(pools):
    ds = build(pools, n_groups=20)
    _ = ds[0]
    assert ds.open_env_count() >= 1
    restored = pickle.loads(pickle.dumps(ds))
    assert restored.open_env_count() == 0            # no LMDB handle crosses a fork
    assert [restored.locate(i) for i in range(448)] == [ds.locate(i) for i in range(448)]
    restored.close()
    ds.close()


# ------------------------------------------------------------------ epoch wiring
def test_set_epoch_continues_the_schedule_instead_of_replaying_it(pools):
    ds = build(pools, group_size=448, n_groups=10)
    epoch1 = [ds.locate(i) for i in range(448)]
    assert ds.epoch_group_offset() == 0
    ds.set_epoch(2)
    assert ds.epoch_group_offset() == 10
    epoch2 = [ds.locate(i) for i in range(448)]
    assert epoch2 != epoch1, "epoch 2 replayed epoch 1's molecules"
    # the integer schedule continues: group 0 of epoch 2 is global group 10
    assert ds.group_counts(0) == SWD.deterministic_group_counts(10, 448, ds.fractions)
    ds.set_epoch(1)
    assert [ds.locate(i) for i in range(448)] == epoch1
    ds.close()


def test_fraction_stays_exact_across_epoch_boundaries(pools):
    ds = build(pools, group_size=448, n_groups=7)
    lnpdb_i = ds.source_names.index("lnpdb")
    total = 0
    for epoch in range(1, 21):                       # 20 epochs x 7 groups = 140 groups
        ds.set_epoch(epoch)
        for g in range(7):
            total += ds.group_counts(g)[lnpdb_i]
    assert total == SWD.cumulative_source_total(140, 448, 0.05)
    ds.close()


# ------------------------------------------------------------------- refusals
def test_a_pool_too_small_for_one_group_is_refused(pools):
    with pytest.raises(ValueError) as err:
        build(pools, f_lnpdb=0.05, group_size=448, n_groups=10, source="tiny")
    message = str(err.value)
    assert "DISTINCT molecules per group" in message
    assert "do not" in message.lower() and "silently" in message.lower()
    assert "scientific review" in message


def test_fractions_must_sum_to_one_and_say_why(pools):
    sources = [{"name": "lnpdb", "lmdbs": pools["lnpdb"], "fraction": 1.0},
               {"name": "virtual_ugi", "lmdbs": pools["virtual"], "fraction": 0.5}]
    with pytest.raises(ValueError, match="MOLECULE PRESENTATION fractions"):
        SWD.SourceWeightedLMDBDataset(sources, group_size=8, n_groups=2)


def test_a_configured_source_with_no_records_is_refused(tmp_path, pools):
    empty = str(tmp_path / "empty.lmdb")
    env = lmdb.open(empty, subdir=False, map_size=1 << 20)
    env.close()
    sources = [{"name": "lnpdb", "lmdbs": [empty], "fraction": 0.05},
               {"name": "virtual_ugi", "lmdbs": pools["virtual"], "fraction": 0.95}]
    with pytest.raises(ValueError, match="is empty"):
        SWD.SourceWeightedLMDBDataset(sources, group_size=8, n_groups=2)


def test_non_integer_lmdb_keys_are_refused_with_a_pointer_to_the_writer(tmp_path, pools):
    path = str(tmp_path / "smiles_keys.lmdb")
    env = lmdb.open(path, subdir=False, map_size=1 << 20)
    with env.begin(write=True) as txn:
        txn.put(b"CCO", pickle.dumps({"smi": "CCO"}))
    env.close()
    sources = [{"name": "virtual_ugi", "lmdbs": [path], "fraction": 1.0}]
    with pytest.raises(ValueError, match="lmdb_writer"):
        SWD.SourceWeightedLMDBDataset(sources, group_size=2, n_groups=1)


def test_group_size_below_two_is_refused(pools):
    with pytest.raises(ValueError, match="group_size must be >= 2"):
        build(pools, group_size=1, n_groups=1)


def test_index_out_of_range(pools):
    ds = build(pools, group_size=448, n_groups=2)
    assert len(ds) == 896
    with pytest.raises(IndexError):
        ds.locate(896)
    ds.close()


# ----------------------------------------------------------------- record reads
def test_records_round_trip_unchanged(pools):
    ds = build(pools, group_size=8, n_groups=4, f_lnpdb=0.25)
    rec = ds[0]
    assert set(rec) >= {"smi", "atoms", "coordinates"}
    assert rec["atoms"] == ["C", "C"]
    si, shard, key = ds.locate(0)
    assert rec["smi"].endswith("-%d" % key)
    ds.close()


def test_three_d_prefix_truncation_never_exposes_a_2d_slot(pools):
    """10 stored slots, last 4 planar; a prefix of 6 must drop every planar one."""
    path = pools["slots"][0]
    counts = bytes([6] * 8)
    sources = [{"name": "virtual_ugi", "lmdbs": [path], "fraction": 1.0}]
    ds = SWD.SourceWeightedLMDBDataset(sources, group_size=4, n_groups=2, seed=1,
                                       three_d_counts={"virtual_ugi": {path: counts}})
    for i in range(len(ds)):
        coords = ds[i]["coordinates"]
        assert len(coords) == 6
        for c in coords:
            assert float(np.abs(np.asarray(c)[:, 2]).max()) > 0, "a planar 2D slot survived"
    ds.close()


def test_three_d_index_length_must_match_the_shard(pools):
    path = pools["slots"][0]
    sources = [{"name": "virtual_ugi", "lmdbs": [path], "fraction": 1.0}]
    with pytest.raises(ValueError, match="3D index length"):
        SWD.SourceWeightedLMDBDataset(sources, group_size=4, n_groups=1,
                                      three_d_counts={"virtual_ugi": {path: bytes([6] * 3)}})


def test_open_environments_stay_within_the_lru_bound(pools):
    sources = [{"name": "virtual_ugi", "lmdbs": pools["virtual"], "fraction": 1.0}]
    ds = SWD.SourceWeightedLMDBDataset(sources, group_size=8, n_groups=20, max_open_envs=1)
    for i in range(len(ds)):
        _ = ds[i]
        assert ds.open_env_count() <= 1
    assert ds.env_stats["evicted"] >= 1
    ds.close()
    assert ds.open_env_count() == 0


# ------------------------------------------------------- held-out concatenation
def test_valid_split_is_a_plain_fixed_concatenation(pools):
    ds = SWD.ConcatLMDBDataset(pools["virtual"], name="valid")
    assert len(ds) == 1000
    # fully enumerated, in shard order, nothing sampled or reweighted
    assert ds.locate(0) == (0, 0, 0)
    assert ds.locate(699) == (0, 0, 699)
    assert ds.locate(700) == (0, 1, 0)
    assert ds[700]["smi"].startswith("ugi1-")
    digest = ds.manifest_digest()
    assert len(digest) == 64
    # the digest is the held-out identity shared by both arms
    assert SWD.ConcatLMDBDataset(pools["virtual"], name="valid").manifest_digest() == digest
    ds.close()


def test_report_is_written_as_json(tmp_path, pools):
    ds = build(pools, n_groups=10)
    out = str(tmp_path / "source_mixture_report.json")
    ds.write_report(out, "train", extra={"arm_label": "CMRI_model-Ugi-LNPDB"})
    import json

    payload = json.load(open(out, encoding="utf-8"))
    assert payload["train"]["arm_label"] == "CMRI_model-Ugi-LNPDB"
    assert payload["train"]["group_size"] == 448
    assert "lmdb_shards" in payload["train"]
    # a second split is merged, not overwritten
    ds.write_report(out, "valid_lnpdb")
    payload = json.load(open(out, encoding="utf-8"))
    assert set(payload) == {"train", "valid_lnpdb"}
    ds.close()


def test_the_production_contract_holds_at_448():
    """The frozen production numbers, on the real schedule arithmetic: 448
    molecules per contrastive group, 22 or 23 of them LNPDB at 5%, and exactly
    5.000000% over the 200,000-update budget.

    This needs no data and no iterator, so it runs everywhere. That the real
    Uni-Core BATCH ITERATOR preserves this composition is a separate claim,
    checked in tests/integration/test_cmri_arm_batch_composition.py (torch +
    unicore + rdkit, so HPC only).
    """
    counts = [SWD.deterministic_group_counts(g, 448, (0.95, 0.05)) for g in range(2000)]
    for g, c in enumerate(counts):
        assert sum(c) == 448, (g, c)
        assert c[1] in (22, 23), (g, c)
    assert {c[1] for c in counts} == {22, 23}, "only one integer appears; the 5% is not exact"
    total = SWD.cumulative_source_total(200000, 448, 0.05)
    assert total == 4480000
    assert abs(total / (200000 * 448) - 0.05) < 1e-12


def test_arm_a_schedule_contains_no_lnpdb_slot_at_448():
    """Arm A takes 100% of its LIPID stream from the virtual library: not
    "almost no LNPDB", none. (Arm A is not 100% virtual overall -- General
    replay takes the derived share in both arms.)"""
    for g in range(2000):
        counts = SWD.deterministic_group_counts(g, 448, (1.0,))
        assert list(counts) == [448], (g, counts)


# ------------------------------- General replay derived from reference weights
HISTORICAL_GENERAL_RECORDS = 18837320
HISTORICAL_VIRTUAL_RECORDS = 15152801


def test_the_reference_weights_reproduce_the_documented_replay_fraction():
    """The final configuration's worked example, from the historical counts:
    floor(0.5 * 18,837,320) = 9,418,660 selected general records, giving
    p_general = 9,418,660 / (9,418,660 + 15,152,801) = 0.38331705... (~38.33%).

    The fraction is DERIVED. These counts are the documented historical ones;
    production measures the real LMDBs and may get a different answer.
    """
    p, prov = SWD.derive_general_replay_fraction(
        HISTORICAL_GENERAL_RECORDS, HISTORICAL_VIRTUAL_RECORDS)
    assert prov["general_selected_records"] == 9418660
    assert prov["virtual_selected_records"] == HISTORICAL_VIRTUAL_RECORDS
    assert abs(p - 0.38331705225016943) < 1e-15
    assert round(100 * p, 2) == 38.33


def test_the_reference_weights_are_dataset_fractions_not_batch_percentages():
    """A weight of 0.5 does not mean 50% of the batch. It selects half the
    general records, and the resulting share depends on both dataset sizes."""
    p_equal, _ = SWD.derive_general_replay_fraction(1000, 1000)
    assert abs(p_equal - (500 / 1500.0)) < 1e-12      # 33.3%, not 50%
    p_big, _ = SWD.derive_general_replay_fraction(10000, 1000)
    assert p_big > p_equal


@pytest.mark.parametrize("n_general,n_virtual", [
    (0, 1000), (1000, 0), (-1, 1000), (1000, -1), (None, 1000), (1000, None)])
def test_an_invalid_count_refuses_rather_than_defaulting(n_general, n_virtual):
    """A wrong replay fraction silently changes the experiment, so there is no
    fallback value."""
    with pytest.raises(SWD.ReplayDerivationError):
        SWD.derive_general_replay_fraction(n_general, n_virtual)


@pytest.mark.parametrize("wg,wv", [(0.0, 1.0), (1.5, 1.0), (0.5, 0.0), (0.5, 2.0), (-0.5, 1.0)])
def test_an_out_of_range_reference_weight_is_refused(wg, wv):
    with pytest.raises(SWD.ReplayDerivationError):
        SWD.derive_general_replay_fraction(1000, 1000, general_weight=wg, virtual_weight=wv)


def test_the_final_arm_compositions():
    """Arm A: general p, virtual 1-p, no LNPDB.
       Arm B: general p, virtual 0.95-p, LNPDB 0.05.
    General is IDENTICAL; the 5% comes out of the virtual share."""
    p, _ = SWD.derive_general_replay_fraction(
        HISTORICAL_GENERAL_RECORDS, HISTORICAL_VIRTUAL_RECORDS)
    va, la, ga = SWD.arm_presentation_fractions(p, 0.0)
    vb, lb, gb = SWD.arm_presentation_fractions(p, 0.05)
    assert ga == gb == p
    assert la == 0.0 and lb == 0.05
    assert abs(va - (1.0 - p)) < 1e-15
    assert abs(vb - (0.95 - p)) < 1e-15
    assert abs(sum((va, la, ga)) - 1.0) < 1e-12
    assert abs(sum((vb, lb, gb)) - 1.0) < 1e-12
    assert round(100 * va, 2) == 61.67
    assert round(100 * vb, 2) == 56.67


def test_general_replay_is_matched_group_by_group_not_just_cumulatively():
    """The source order puts VIRTUAL last so it absorbs the rounding. General
    and LNPDB are scheduled exactly, so the two arms see the SAME number of
    General molecules in every single group -- which is what makes General the
    shared baseline rather than an approximately shared one."""
    p, _ = SWD.derive_general_replay_fraction(
        HISTORICAL_GENERAL_RECORDS, HISTORICAL_VIRTUAL_RECORDS)
    va, la, ga = SWD.arm_presentation_fractions(p, 0.0)
    vb, lb, gb = SWD.arm_presentation_fractions(p, 0.05)
    for g in range(2000):
        ca = SWD.deterministic_group_counts(g, 448, [ga, la, va])
        cb = SWD.deterministic_group_counts(g, 448, [gb, lb, vb])
        assert ca[0] == cb[0], (g, ca, cb)       # identical General count
        assert sum(ca) == sum(cb) == 448
        assert ca[1] == 0                        # arm A: no LNPDB, ever
        assert cb[1] in (22, 23)                 # arm B: the 5% schedule
        assert ca[0] in (171, 172)


def test_the_cumulative_budgets_match_the_final_configuration():
    """200,000 x 448 = 89,600,000 presentations per arm; 4,480,000 LNPDB in
    arm B; identical cumulative General in both."""
    p, _ = SWD.derive_general_replay_fraction(
        HISTORICAL_GENERAL_RECORDS, HISTORICAL_VIRTUAL_RECORDS)
    va, la, ga = SWD.arm_presentation_fractions(p, 0.0)
    vb, lb, gb = SWD.arm_presentation_fractions(p, 0.05)
    total = 200000 * 448
    assert total == 89600000
    assert SWD.cumulative_source_total(200000, 448, lb) == 4480000
    assert SWD.cumulative_source_total(200000, 448, la) == 0
    cum_a = SWD.cumulative_source_total(200000, 448, ga)
    cum_b = SWD.cumulative_source_total(200000, 448, gb)
    assert cum_a == cum_b
    assert abs(cum_a / float(total) - p) < 1e-6


def test_replay_plus_lnpdb_must_leave_room_for_the_virtual_library():
    """Fail closed instead of shrinking a source to fit."""
    with pytest.raises(SWD.ReplayDerivationError):
        SWD.arm_presentation_fractions(0.96, 0.05)

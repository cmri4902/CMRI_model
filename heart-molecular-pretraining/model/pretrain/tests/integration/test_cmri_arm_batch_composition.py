"""What the REAL Uni-Core batch iterator delivers for each CMRI_model arm.

Why this module exists
----------------------
`tools/check_source_sampler.py --batches K` verifies the sampler's INDEX
SPACE. That proves the schedule is right but NOT that the batch iterator
preserves it: shuffling, ``batch_by_size``, the epoch wrappers or the collater
could reorder, drop or regroup records on the way to the model.

Everything here goes through the real objects, configured with the
PRODUCTION argv (``verify_cmri_model_hpc.arm_training_argv``, the single
definition the HPC verifier also uses) parsed by Uni-Core's own option
parser: the registered task, ``load_dataset`` (including its epoch-propagation
self-check), ``Add2DConformerDataset``, both view pipelines,
``PairSampledNestedDictionaryDataset``, ``task.get_batch_iterator``,
``EpochBatchIterator`` and the production collater.

GROUND TRUTH IS INDEPENDENT OF THE SAMPLER
------------------------------------------
The three synthetic sources are built from DISJOINT molecule pools (General
fixture molecules, one half of the Ugi fixture library as "virtual", the other
half as "LNPDB"). The source of every delivered molecule is therefore read
from its SMILES in the COLLATED batch (``target.smi_name``) -- not from the
sampler's own bookkeeping -- and compared with the schedule.

THE COLLATED STRUCTURE (asserted, not assumed)
----------------------------------------------
``{"net_input": {src_tokens, src_coord, src_distance, src_edge_type},
   "target": {tokens_target, distance_target, coord_target, smi_name}}``
with 2*B rows: rows [0, B) are view 0 and rows [B, 2B) are view 1 of the SAME
molecules in the SAME order -- the loss pairs row i with row B+i
(``encoder_rep.chunk(2)``). There is no "id" field.

WHERE THIS RUNS
---------------
It needs torch, the pinned Uni-Core and rdkit. It runs in ``heart_gpu`` on the
HPC (check 5 of ``scripts/verify_cmri_model_hpc.sh``) and in any CPU
environment that has those three packages.
"""
import os
import pickle
import sys

import numpy as np
import pytest

TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRETRAIN_DIR = os.path.dirname(TESTS_DIR)
MODEL_ROOT = os.path.dirname(PRETRAIN_DIR)
sys.path.insert(0, os.path.join(PRETRAIN_DIR, "tools"))
sys.path.insert(0, TESTS_DIR)

torch = pytest.importorskip("torch", reason="the real iterator needs torch")
pytest.importorskip("unicore", reason="the real iterator needs Uni-Core")
pytest.importorskip("rdkit", reason="Add2DConformerDataset needs rdkit")

import lipid_fixtures  # noqa: E402

GROUP_SIZE = 8          # fixture scale; the production group (448) is tested below
LNPDB_FRACTION = 0.25   # fixture scale; production is 0.05 (tested at 448)
PRODUCTION_GROUP = 448
PRODUCTION_LNPDB = 0.05
PRODUCTION_UPDATES = 200000
PRODUCTION_TOLERANCE = 1e-6
VIRTUAL_EPOCH = 5       # small, so epoch boundaries are crossed quickly

# Inputs to the General replay derivation (the documented historical counts).
# The FRACTION is never hardcoded -- it is derived from these.
HISTORICAL_GENERAL_RECORDS = 18837320
HISTORICAL_VIRTUAL_RECORDS = 15152801
EXPECTED_P_GENERAL = 0.38331705225016943

GENERAL, VIRTUAL, LNPDB = "general", "virtual_ugi", "lnpdb"


# --------------------------------------------------------------------- fixtures
def _read_records(paths):
    import lmdb

    out = []
    for path in paths:
        env = lmdb.open(path, subdir=False, readonly=True, lock=False)
        with env.begin() as txn:
            n = txn.stat()["entries"]
            out.extend(pickle.loads(txn.get(str(i).encode("ascii"))) for i in range(n))
        env.close()
    return out


def _write_shards(directory, prefix, records, n_records, per_shard):
    """Integer-keyed LMDB shards holding ``n_records`` records cycled from
    ``records``. Records are distinct KEYS; identities repeat on purpose
    (records and molecular identities are not the same thing)."""
    import lmdb

    os.makedirs(directory, exist_ok=True)
    paths = []
    for start in range(0, n_records, per_shard):
        path = os.path.join(directory, "%s_%03d.lmdb" % (prefix, len(paths)))
        env = lmdb.open(path, map_size=256 * 1024 * 1024, subdir=False)
        with env.begin(write=True) as txn:
            for key, i in enumerate(range(start, min(start + per_shard, n_records))):
                txn.put(str(key).encode("ascii"),
                        pickle.dumps(records[i % len(records)], protocol=4))
        env.close()
        paths.append(path)
    return paths


def _write_splits(directory, train, valid):
    import json

    rel = lambda ps: [os.path.relpath(p, directory).replace(os.sep, "/") for p in ps]  # noqa: E731
    path = os.path.join(directory, "splits.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"complete": True, "smoke": True, "train": rel(train),
                   "valid": rel(valid)}, fh)
    return path


def _build_sources(root, *, n_general, n_virtual, n_lnpdb, per_shard):
    """General / virtual / LNPDB sources with DISJOINT SMILES pools."""
    ugi = lipid_fixtures.full_lipid_pipeline(os.path.join(root, "ugi"), limit=16, n_3d=2)
    import json

    with open(ugi["splits"], encoding="utf-8") as fh:
        meta = json.load(fh)
    base = os.path.dirname(ugi["splits"])
    ugi_records = _read_records([os.path.join(base, p) for p in meta["train"] + meta["valid"]])
    by_smi = {}
    for rec in ugi_records:
        by_smi.setdefault(rec["smi"], rec)
    pool = [by_smi[k] for k in sorted(by_smi)]
    assert len(pool) >= 8, "the Ugi fixture produced only %d distinct molecules" % len(pool)
    half = len(pool) // 2
    virtual_pool, lnpdb_pool = pool[:half], pool[half:]

    gdir = os.path.join(root, "general")
    lipid_fixtures.write_general_lmdb_dir(gdir, n_3d=2, n_train=7, n_valid=1)
    general_pool = _read_records([os.path.join(gdir, "train.lmdb"),
                                  os.path.join(gdir, "valid.lmdb")])
    # rewrite train/valid at the requested size (valid.lmdb is the retention monitor)
    for split, n in (("train", n_general), ("valid", 4)):
        path = os.path.join(gdir, split + ".lmdb")
        for p in (path, path + "-lock"):
            if os.path.exists(p):
                os.remove(p)
        tmp = _write_shards(gdir, "tmp_" + split, general_pool, n, n)
        os.replace(tmp[0], path)

    vdir = os.path.join(root, "virtual")
    v_train = _write_shards(vdir, "train", virtual_pool, n_virtual, per_shard)
    v_valid = _write_shards(vdir, "valid", virtual_pool, 4, 4)
    ldir = os.path.join(root, "lnpdb")
    l_train = _write_shards(ldir, "train", lnpdb_pool, n_lnpdb, per_shard)
    l_valid = _write_shards(ldir, "valid", lnpdb_pool, 4, 4)

    smiles = {GENERAL: {r["smi"] for r in general_pool},
              VIRTUAL: {r["smi"] for r in virtual_pool},
              LNPDB: {r["smi"] for r in lnpdb_pool}}
    assert not (smiles[GENERAL] & smiles[VIRTUAL] or smiles[GENERAL] & smiles[LNPDB]
                or smiles[VIRTUAL] & smiles[LNPDB]), "fixture pools must be disjoint"
    return {"general": gdir,
            "virtual_splits": _write_splits(vdir, v_train, v_valid),
            "lnpdb_splits": _write_splits(ldir, l_train, l_valid),
            "smiles": smiles}


@pytest.fixture(scope="module")
def arm_data(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("cmri_arm_data"))
    return _build_sources(root, n_general=24, n_virtual=24, n_lnpdb=12, per_shard=10)


@pytest.fixture(scope="module")
def production_data(tmp_path_factory):
    """Enough records for 448-molecule groups: General <= 172, virtual <= 254
    (arm A) and LNPDB <= 23 distinct records per group."""
    root = str(tmp_path_factory.mktemp("cmri_arm_data_448"))
    return _build_sources(root, n_general=200, n_virtual=300, n_lnpdb=40, per_shard=128)


def make_arm_task(data, *, lnpdb_fraction, group_size=GROUP_SIZE, max_update=None,
                  horizon=PRODUCTION_UPDATES, tolerance=PRODUCTION_TOLERANCE,
                  virtual_epoch=VIRTUAL_EPOCH, load=True):
    """The PRODUCTION argv, parsed by Uni-Core's own parser.

    Overrides are appended (argparse: last wins) and are only the fixture
    necessities: the smoke-data opt-in, a small virtual epoch, and -- where a
    test simulates a smoke run or segment 1 -- a shorter --max-update.
    """
    from unicore import options, tasks, utils
    from verify_cmri_model_hpc import arm_training_argv

    argv = arm_training_argv(
        MODEL_ROOT, data["general"], data["virtual_splits"],
        data["lnpdb_splits"] if lnpdb_fraction > 0 else None,
        lnpdb_fraction, group_size,
        general_records=HISTORICAL_GENERAL_RECORDS,
        virtual_records=HISTORICAL_VIRTUAL_RECORDS)
    argv += ["--allow-smoke-lipid-data",
             "--source-virtual-epoch-groups", str(virtual_epoch),
             "--require-source-fraction-tolerance", repr(tolerance)]
    if horizon is None:
        argv += ["--source-schedule-horizon-updates", str(max_update or PRODUCTION_UPDATES)]
    else:
        argv += ["--source-schedule-horizon-updates", str(horizon)]
    if max_update is not None:
        argv += ["--max-update", str(max_update)]
    parser = options.get_training_parser()
    args = options.parse_args_and_arch(parser, input_args=argv)
    utils.import_user_module(args)
    task = tasks.setup_task(args)
    if load:
        task.load_dataset("train")
        return task, task.dataset("train")
    return task, None


def sampler_of(task):
    return task._train_sampler


def make_iterator(task, dataset, group_size=GROUP_SIZE, epoch=1):
    """The task's OWN iterator, with the argument names of the pinned Uni-Core
    (``batch_size``; there is no ``max_sentences`` / ``max_tokens``)."""
    return task.get_batch_iterator(
        dataset=dataset, batch_size=group_size, ignore_invalid_inputs=True,
        required_batch_size_multiple=1, seed=task.args.seed, num_shards=1, shard_id=0,
        num_workers=0, epoch=epoch, data_buffer_size=0, disable_iterator_cache=True)


def take(epoch_itr, n):
    out = []
    for i, batch in enumerate(epoch_itr):
        out.append(batch)
        if len(out) >= n:
            break
    return out


def delivered_sources(batch, smiles, group_size):
    """Source of every molecule of view 0, read from the collated SMILES."""
    names = list(batch["target"]["smi_name"])
    assert len(names) == 2 * group_size
    out = []
    for smi in names[:group_size]:
        hits = [s for s, pool in smiles.items() if smi in pool]
        assert len(hits) == 1, "delivered SMILES %r belongs to %s" % (smi, hits)
        out.append(hits[0])
    return out


def expected_smiles(sampler, group):
    """SMILES the schedule places in this group, read straight from the LMDB
    files (not through the sampler's caches)."""
    import lmdb

    out = []
    for slot in range(sampler.group_size):
        _, shard, key = sampler.locate(group * sampler.group_size + slot)
        env = lmdb.open(sampler.db_paths[shard], subdir=False, readonly=True, lock=False)
        with env.begin() as txn:
            out.append(pickle.loads(txn.get(str(key).encode("ascii")))["smi"])
        env.close()
    return out


def scheduled_counts(sampler, group):
    counts = sampler.group_counts(group)
    return {name: counts[i] for i, name in enumerate(sampler.source_names)}


# ------------------------------------------------- the production collater
def test_the_production_collater_structure(arm_data):
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    batch = take(make_iterator(task, ds).next_epoch_itr(shuffle=False), 1)[0]
    assert sorted(batch) == ["net_input", "target"]
    assert sorted(batch["net_input"]) == ["src_coord", "src_distance", "src_edge_type",
                                          "src_tokens"]
    assert sorted(batch["target"]) == ["coord_target", "distance_target", "smi_name",
                                       "tokens_target"]
    tokens = batch["net_input"]["src_tokens"]
    assert tokens.shape[0] == 2 * GROUP_SIZE, "two views of B molecules -> 2B rows"
    assert batch["net_input"]["src_coord"].shape[:2] == tokens.shape
    assert batch["net_input"]["src_distance"].shape == (tokens.shape[0], tokens.shape[1],
                                                        tokens.shape[1])
    assert batch["target"]["tokens_target"].shape == tokens.shape
    assert len(batch["target"]["smi_name"]) == 2 * GROUP_SIZE


# ----------------------------------------------------- arm B, real iterator
def test_arm_b_batches_are_the_scheduled_groups_in_order(arm_data):
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    sampler = sampler_of(task)
    itr = make_iterator(task, ds)
    assert [list(b) for b in itr.frozen_batches[:4]] == [
        list(range(g * GROUP_SIZE, (g + 1) * GROUP_SIZE)) for g in range(4)], \
        "the iterator regrouped or reordered the index space"
    for g, batch in enumerate(take(itr.next_epoch_itr(shuffle=False), 4)):
        names = list(batch["target"]["smi_name"])
        assert names[:GROUP_SIZE] == expected_smiles(sampler, g), (
            "group %d: the delivered molecules are not the scheduled ones" % g)
        got = delivered_sources(batch, arm_data["smiles"], GROUP_SIZE)
        want = scheduled_counts(sampler, g)
        assert {s: got.count(s) for s in want} == want, (g, got, want)


def test_arm_b_lnpdb_count_per_group_is_one_of_the_two_integers(arm_data):
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    allowed = {int(np.floor(GROUP_SIZE * LNPDB_FRACTION)),
               int(np.ceil(GROUP_SIZE * LNPDB_FRACTION))}
    total = 0
    batches = take(make_iterator(task, ds).next_epoch_itr(shuffle=False), VIRTUAL_EPOCH)
    for batch in batches:
        n = delivered_sources(batch, arm_data["smiles"], GROUP_SIZE).count(LNPDB)
        assert n in allowed
        total += n
    assert total == int(np.floor(len(batches) * GROUP_SIZE * LNPDB_FRACTION))


# ----------------------------------------------------- arm A, real iterator
def test_arm_a_delivers_no_lnpdb_record_at_all(arm_data):
    """No LNPDB, ever -- checked on delivered SMILES and on the files opened.
    Arm A is NOT General-free: it replays General at the derived fraction."""
    task, ds = make_arm_task(arm_data, lnpdb_fraction=0.0)
    sampler = sampler_of(task)
    assert LNPDB not in sampler.source_names
    lnpdb_dir = os.path.dirname(arm_data["lnpdb_splits"])
    assert not any(os.path.commonpath([p, lnpdb_dir]) == lnpdb_dir for p in sampler.db_paths)
    itr = make_iterator(task, ds)
    for epoch in (1, 2):                       # across an epoch boundary as well
        for batch in itr.next_epoch_itr(shuffle=False):
            assert LNPDB not in delivered_sources(batch, arm_data["smiles"], GROUP_SIZE)


@pytest.mark.parametrize("lnpdb_fraction", [0.0, LNPDB_FRACTION])
def test_both_arms_replay_general_at_the_derived_fraction(arm_data, lnpdb_fraction):
    task, ds = make_arm_task(arm_data, lnpdb_fraction=lnpdb_fraction)
    sampler = sampler_of(task)
    gi = sampler.source_names.index(GENERAL)
    assert abs(sampler.fractions[gi] - EXPECTED_P_GENERAL) < 1e-15
    delivered = 0
    batches = take(make_iterator(task, ds).next_epoch_itr(shuffle=False), VIRTUAL_EPOCH)
    for batch in batches:
        delivered += delivered_sources(batch, arm_data["smiles"], GROUP_SIZE).count(GENERAL)
    # exactly the integer schedule: floor(N * p)
    assert delivered == int(np.floor(len(batches) * GROUP_SIZE * EXPECTED_P_GENERAL))


def test_the_two_arms_receive_identical_general_molecules_per_group(arm_data):
    """General is the shared baseline: same COUNT and the same RECORDS in every
    group of both arms, across an epoch boundary."""
    per_arm = {}
    for fraction in (0.0, LNPDB_FRACTION):
        task, ds = make_arm_task(arm_data, lnpdb_fraction=fraction)
        itr = make_iterator(task, ds)
        groups = []
        for _ in range(2):                                   # epochs 1 and 2
            for batch in itr.next_epoch_itr(shuffle=False):
                names = list(batch["target"]["smi_name"])[:GROUP_SIZE]
                groups.append(sorted(s for s in names if s in arm_data["smiles"][GENERAL]))
        per_arm[fraction] = groups
    a, b = per_arm[0.0], per_arm[LNPDB_FRACTION]
    assert len(a) == len(b) == 2 * VIRTUAL_EPOCH
    for g, (ga, gb) in enumerate(zip(a, b)):
        assert ga == gb, "group %d: arm A General %s != arm B General %s" % (g, ga, gb)


# --------------------------------------------------------------- the two views
def _original_tokens(batch, pad):
    src = batch["net_input"]["src_tokens"]
    tgt = batch["target"]["tokens_target"]
    return torch.where(tgt != pad, tgt, src), tgt != pad


def test_both_views_are_the_same_molecules_in_the_same_order(arm_data):
    """Identity and order are verified WITHOUT comparing masked tokens: the
    SMILES of row i and row B+i, and the UNMASKED token sequence (masked
    positions restored from tokens_target) must agree."""
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    pad = task.dictionary.pad()
    for batch in take(make_iterator(task, ds).next_epoch_itr(shuffle=False), 3):
        names = list(batch["target"]["smi_name"])
        assert names[:GROUP_SIZE] == names[GROUP_SIZE:], "views are not row-aligned"
        original, _ = _original_tokens(batch, pad)
        v0, v1 = original[:GROUP_SIZE], original[GROUP_SIZE:]
        assert torch.equal(v0, v1), "the unmasked atom sequences of the two views differ"


def test_the_two_views_are_independent_augmentations(arm_data):
    """Independent views: masks and coordinates are sampled separately, so the
    positives are not byte-identical (LUMI's 'identical' behaviour)."""
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    assert task.args.contrastive_view_mode == "independent"
    assert task.args.mask_prob == 0.15
    pad = task.dictionary.pad()
    masks_differ = coords_differ = 0
    rate_num = rate_den = 0
    for batch in take(make_iterator(task, ds).next_epoch_itr(shuffle=False), VIRTUAL_EPOCH):
        _, masked = _original_tokens(batch, pad)
        coords = batch["net_input"]["src_coord"]
        real = batch["net_input"]["src_tokens"] != pad
        for i in range(GROUP_SIZE):
            if not torch.equal(masked[i], masked[GROUP_SIZE + i]):
                masks_differ += 1
            if not torch.allclose(coords[i], coords[GROUP_SIZE + i]):
                coords_differ += 1
        rate_num += int(masked.sum())
        rate_den += int(real.sum()) - 2 * 2 * GROUP_SIZE   # minus BOS/EOS per row
    n = VIRTUAL_EPOCH * GROUP_SIZE
    assert coords_differ == n, "%d of %d positive pairs share coordinates" % (n - coords_differ, n)
    assert masks_differ > 0.5 * n, "the two views share their mask in %d of %d pairs" % (
        n - masks_differ, n)
    # the masking rate is the production 0.15 (binomial; loose bounds at this size)
    assert 0.07 < rate_num / float(rate_den) < 0.25, rate_num / float(rate_den)


# ------------------------------------------------------- epochs and resume
def test_epoch_transitions_continue_the_schedule_through_the_iterator(arm_data):
    """One EpochBatchIterator, two epochs: epoch 2 must deliver the records of
    global groups n..2n-1 (not a replay of epoch 1), and the DELIVERED
    molecules -- not only the sampler's bookkeeping -- must follow."""
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    sampler = sampler_of(task)
    itr = make_iterator(task, ds)
    epoch1 = [list(b["target"]["smi_name"])[:GROUP_SIZE]
              for b in itr.next_epoch_itr(shuffle=False)]
    assert itr.epoch == 1 and sampler.epoch == 1
    epoch2 = [list(b["target"]["smi_name"])[:GROUP_SIZE]
              for b in itr.next_epoch_itr(shuffle=False)]
    assert itr.epoch == 2 and sampler.epoch == 2
    assert sampler.epoch_group_offset() == VIRTUAL_EPOCH
    for g in range(VIRTUAL_EPOCH):
        assert epoch2[g] == expected_smiles(sampler, g), (
            "epoch 2 group %d delivered stale or wrong molecules" % g)
        # the integer schedule continues: global group n+g, not g
        got = delivered_sources({"target": {"smi_name": epoch2[g] * 2}},
                                arm_data["smiles"], GROUP_SIZE)
        want = scheduled_counts(sampler, g)
        assert {s: got.count(s) for s in want} == want
    assert epoch1 != epoch2, "epoch 2 replayed epoch 1"


def test_set_epoch_none_keeps_the_active_epoch(arm_data):
    from unimol.data import Add2DConformerDataset

    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    sampler = sampler_of(task)
    ds.set_epoch(3)
    assert sampler.epoch_group_offset() == 2 * VIRTUAL_EPOCH
    sampler.set_epoch(None)                          # direct: no TypeError
    ds.set_epoch(None)                               # through the whole chain
    Add2DConformerDataset(sampler, "smi", "atoms", "coordinates")   # constructor path
    assert sampler.epoch == 3 and sampler.epoch_group_offset() == 2 * VIRTUAL_EPOCH
    with pytest.raises(ValueError):
        sampler.set_epoch(0)


def test_load_dataset_leaves_the_epoch_it_found(arm_data):
    """The load-time epoch self-check must restore the epoch, so a reload
    during a resumed run does not rewind the schedule."""
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    sampler = sampler_of(task)
    assert sampler.epoch == 1
    ds.set_epoch(4)
    task._verify_epoch_propagation(ds, sampler)
    assert sampler.epoch == 4


def test_epoch_check_rejects_a_wrapper_in_place_of_the_sampler(arm_data):
    """Regression (HPC): the check was handed Add2DConformerDataset."""
    from unimol.data import Add2DConformerDataset

    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    wrapper = Add2DConformerDataset(sampler_of(task), "smi", "atoms", "coordinates")
    with pytest.raises(RuntimeError, match="Pass the sampler"):
        task._verify_epoch_propagation(ds, wrapper)


def test_a_record_read_before_an_epoch_change_is_not_served_after_it(arm_data):
    """Regression: the sampler's record cache was keyed on the index alone."""
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    sampler = sampler_of(task)
    before = [sampler[i]["smi"] for i in range(GROUP_SIZE)]
    sampler.set_epoch(2)
    after = [sampler[i]["smi"] for i in range(GROUP_SIZE)]
    assert after == expected_smiles(sampler, 0)
    assert before != after


@pytest.mark.parametrize("stop_after", [2, VIRTUAL_EPOCH + 2, VIRTUAL_EPOCH])
def test_resume_from_iterator_state_continues_the_schedule(arm_data, stop_after):
    """A resumed job (new task, new dataset, iterator state from the
    checkpoint) delivers exactly the batches the uninterrupted run would have,
    mid-epoch, in a later epoch, and exactly at an epoch boundary."""
    total = 2 * VIRTUAL_EPOCH + 3

    def run(itr, n):
        out = []
        while len(out) < n:
            epoch_itr = itr.next_epoch_itr(shuffle=False)
            for batch in epoch_itr:
                out.append(list(batch["target"]["smi_name"]))
                if len(out) >= n:
                    break
        return out

    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    reference = run(make_iterator(task, ds), total)

    task1, ds1 = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    itr1 = make_iterator(task1, ds1)
    first = run(itr1, stop_after)
    state = itr1.state_dict()

    # what Uni-Core's checkpoint_utils.load_checkpoint does on resume
    task2, ds2 = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    itr2 = make_iterator(task2, ds2, epoch=state["epoch"])
    itr2.load_state_dict(state)
    resumed = run(itr2, total - stop_after)
    assert first + resumed == reference


# ------------------------------- records vs canonical molecular identities
def test_records_and_identities_are_counted_separately(arm_data):
    """A group holds distinct RECORDS; identities may repeat (the fixture
    replicates a few molecules across many records on purpose)."""
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    sampler = sampler_of(task)
    for g in range(VIRTUAL_EPOCH):
        records = [sampler.locate(g * GROUP_SIZE + s) for s in range(GROUP_SIZE)]
        assert len(set(records)) == GROUP_SIZE, "a record repeats inside group %d" % g


# ------------------------------------- source-fraction tolerance and horizon
def test_the_tolerance_is_checked_over_the_horizon_not_the_prefix(arm_data):
    """A short invocation (smoke run / segment 1) over N_p presentations cannot
    meet 1e-6 when 1/N_p > 1e-6 -- for ANY integer allocation. The contract is
    checked at the unchanged production tolerance over the production horizon,
    and the prefix is checked to be EXACTLY the integer schedule."""
    # 40 updates x 8 = 320 presentations: rounding alone is ~1e-3
    with pytest.raises(ValueError, match="integer group schedule"):
        make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION, max_update=40, horizon=None)
    task, _ = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION, max_update=40)
    assert task.args.require_source_fraction_tolerance == PRODUCTION_TOLERANCE
    task2, _ = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION, max_update=40,
                             load=False)
    raw, report = task2._build_train_source("train")
    check = report["schedule_check"]
    assert check["tolerance"] == PRODUCTION_TOLERANCE
    assert check["horizon_groups"] == PRODUCTION_UPDATES
    assert check["this_invocation_groups"] == 40 and check["this_invocation_is_prefix"]
    for name, row in check["this_invocation"].items():
        assert row["deviation"] < check["this_invocation_quantisation_bound"]


def test_a_horizon_shorter_than_the_run_is_refused(arm_data):
    with pytest.raises(ValueError, match="horizon"):
        make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION, max_update=500, horizon=100)


# ------------------------------------------------ production group size 448
@pytest.mark.parametrize("lnpdb_fraction", [0.0, PRODUCTION_LNPDB])
def test_production_448_composition_through_the_real_iterator(production_data,
                                                              lnpdb_fraction):
    task, ds = make_arm_task(production_data, lnpdb_fraction=lnpdb_fraction,
                             group_size=PRODUCTION_GROUP, virtual_epoch=3)
    sampler = sampler_of(task)
    assert task.args.batch_size == PRODUCTION_GROUP
    for g, batch in enumerate(take(make_iterator(task, ds, PRODUCTION_GROUP)
                                   .next_epoch_itr(shuffle=False), 2)):
        assert batch["net_input"]["src_tokens"].shape[0] == 2 * PRODUCTION_GROUP
        got = delivered_sources(batch, production_data["smiles"], PRODUCTION_GROUP)
        assert len(got) == PRODUCTION_GROUP
        want = scheduled_counts(sampler, g)
        assert {s: got.count(s) for s in want} == want
        assert got.count(GENERAL) in (171, 172)
        if lnpdb_fraction:
            assert got.count(LNPDB) in (22, 23)
        else:
            assert got.count(LNPDB) == 0


# ------------------------------------------------------------- validation
def test_validation_subsets_are_fixed_manifests_shared_by_both_arms(arm_data):
    """valid / valid_general (both arms) and valid_lnpdb (arm B) load through
    the real iterator as fixed, fully enumerated manifests with identical
    digests in both arms; arm A cannot silently evaluate on valid_lnpdb."""
    digests = {}
    for fraction in (0.0, LNPDB_FRACTION):
        task, _ = make_arm_task(arm_data, lnpdb_fraction=fraction, load=False)
        splits = ["valid", "valid_general"] + (["valid_lnpdb"] if fraction else [])
        for split in splits:
            raw, report = task._build_valid_source(split)
            digests.setdefault(split, set()).add(report["manifest_digest"])
            task.load_dataset(split)
            ds = task.dataset(split)
            itr = task.get_batch_iterator(
                dataset=ds, batch_size=GROUP_SIZE, ignore_invalid_inputs=False,
                required_batch_size_multiple=1, seed=1, num_workers=0, epoch=1,
                disable_iterator_cache=True)
            names = []
            for batch in itr.next_epoch_itr(shuffle=False):
                rows = list(batch["target"]["smi_name"])
                half = len(rows) // 2
                assert rows[:half] == rows[half:]
                names.extend(rows[:half])
            assert len(names) == len(raw) == 4
            pool = {"valid": VIRTUAL, "valid_general": GENERAL, "valid_lnpdb": LNPDB}[split]
            assert set(names) <= arm_data["smiles"][pool]
        if not fraction:
            with pytest.raises(KeyError):
                task.load_dataset("valid_lnpdb")
    assert all(len(v) == 1 for v in digests.values()), digests

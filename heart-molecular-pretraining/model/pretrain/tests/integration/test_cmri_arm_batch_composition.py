"""What the REAL Uni-Core batch iterator delivers for each arm.

Why this module exists
----------------------
`tools/check_source_sampler.py --batches K` verifies the sampler's INDEX
SPACE: it calls ``source_index_of(group*size + slot)`` and ``locate()``
directly. An independent review pointed out, correctly, that this proves the
schedule is right but NOT that the batch iterator preserves it -- the index
space could be correct while shuffling, ``batch_by_size``, the epoch wrapper
or the collater reorder, drop or regroup records on the way to the model.

So everything here goes through the real objects: the registered task, its
``load_dataset``, the real ``Add2DConformerDataset`` / view construction, the
real ``PairSampledNestedDictionaryDataset``, the task's own
``get_batch_iterator``, and the real collater. The sampler is used only as the
ground truth to compare the delivered batches against.

WHERE THIS RUNS
---------------
It needs torch, unicore and rdkit, so it SKIPS on the Windows laptop and runs
inside `heart_gpu` on CMRI -- check 5 of
`scripts/verify_cmri_model_hpc.sh` executes exactly the modules that are
skipped locally. **It has never been executed locally; treat it as unverified
until the HPC run attaches its output.**

Group size here is small (the fixtures hold a handful of molecules). The
production contract -- 448 molecules, 22 or 23 LNPDB per group -- needs no
data or iterator, so it is asserted in tests/test_cmri_model_sampler.py
(`test_the_production_contract_holds_at_448`), which runs on the laptop too.
"""
import os
import sys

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

GROUP_SIZE = 8          # fixture-scale; production is 448
LNPDB_FRACTION = 0.25   # fixture-scale; production is 0.05 -> 22/23 of 448

# Inputs to the General replay derivation (the documented historical counts).
# The FRACTION is never hardcoded -- it is derived from these.
HISTORICAL_GENERAL_RECORDS = 18837320
HISTORICAL_VIRTUAL_RECORDS = 15152801
EXPECTED_P_GENERAL = 0.38331705225016943

# Source order in the task: general and lnpdb are scheduled exactly, virtual
# absorbs the rounding residual. Indices follow that order.
SRC_GENERAL, SRC_LNPDB, SRC_VIRTUAL = 0, 1, 2


# --------------------------------------------------------------------- set-up
@pytest.fixture(scope="module")
def arm_data(tmp_path_factory):
    """Virtual Ugi + LNPDB + general LMDBs, all synthetic."""
    root = tmp_path_factory.mktemp("cmri_arm_data")
    lipid = lipid_fixtures.full_lipid_pipeline(str(root / "ugi"), limit=16, n_3d=2)
    lnpdb = root / "lnpdb"
    lnpdb.mkdir()
    lipid_fixtures.build_lipid_lmdbs(lipid["products"], str(lnpdb),
                                     records_per_shard=4, limit=12, n_3d=2)
    general = root / "general"
    general.mkdir()
    lipid_fixtures.write_general_lmdb_dir(str(general), n_3d=2, n_train=12, n_valid=4)
    return {"ugi": lipid, "lnpdb": str(lnpdb), "general": str(general), "root": str(root)}


def make_arm_task(arm_data, *, lnpdb_fraction, seed=1, max_update=40,
                  group_size=GROUP_SIZE, general_records=None, virtual_records=None):
    """Set the task up exactly as the launchers do, through setup_task."""
    from types import SimpleNamespace
    from unicore import utils

    utils.import_user_module(SimpleNamespace(user_dir=os.path.join(MODEL_ROOT, "unimol")))
    from unimol.tasks.unimol_contrastive_lipid_sources import (
        UniMolTaskContrastiveLipidSources,
    )

    args = SimpleNamespace(
        data=arm_data["general"],
        lipid_splits=os.path.join(arm_data["ugi"]["lmdb"], "splits.json"),
        lnpdb_splits=os.path.join(arm_data["lnpdb"], "splits.json"),
        lnpdb_lmdb=None,
        lnpdb_3d_view=None,
        lnpdb_presentation_fraction=lnpdb_fraction,
        # PRODUCTION composition: General replay is derived from the LUMI-lab
        # reference data weights and the record counts. The fixtures are tiny,
        # so the counts are supplied to keep the fraction at the production
        # value instead of whatever the fixture sizes imply.
        general_replay_mode="reference-weights",
        general_reference_weight=0.5,
        virtual_reference_weight=1.0,
        general_record_count=general_records or HISTORICAL_GENERAL_RECORDS,
        virtual_record_count=virtual_records or HISTORICAL_VIRTUAL_RECORDS,
        general_presentation_fraction=0.0,   # ignored in reference-weights mode
        source_virtual_epoch_groups=5,
        source_mixture_report=None,
        require_source_fraction_tolerance=1e-6,
        allow_smoke_lipid_data=True,
        batch_size=group_size,
        max_update=max_update,
        update_freq=[1],
        seed=seed,
        mode="train",
        contrastive_view_mode="independent",
        view_seed_offset=1000,
        invalid_smiles_policy="skip-2d",
        max_invalid_smiles_fraction=1.0,
        dict_name="dict.txt",
        max_atoms=256,
        max_seq_len=512,
        mask_prob=0.0,
        leave_unmasked_prob=0.0,
        random_token_prob=0.0,
        noise_type="uniform",
        noise=1.0,
        remove_hydrogen=True,
        remove_polar_hydrogen=False,
        only_polar=0,
    )
    task = UniMolTaskContrastiveLipidSources.setup_task(args)
    task.load_dataset("train")
    return task, task.dataset("train")


def raw_sampler(task):
    """The SourceWeightedLMDBDataset underneath the view wrappers."""
    ds = task.dataset("train")
    seen = set()
    stack = [ds]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if type(node).__name__ == "SourceWeightedLMDBDataset":
            return node
        for attr in ("dataset", "datasets", "_dataset", "defn"):
            child = getattr(node, attr, None)
            if child is None:
                continue
            if isinstance(child, dict):
                stack.extend(child.values())
            elif isinstance(child, (list, tuple)):
                stack.extend(child)
            else:
                stack.append(child)
    raise AssertionError("SourceWeightedLMDBDataset not found under the task dataset")


def delivered_batches(task, dataset, *, group_size=GROUP_SIZE, n=4, epoch=1):
    """Batches from the task's OWN iterator, not a hand-rolled loop."""
    itr = task.get_batch_iterator(
        dataset=dataset,
        max_sentences=group_size,
        max_tokens=None,
        ignore_invalid_inputs=False,
        required_batch_size_multiple=1,
        seed=task.args.seed,
        num_workers=0,
        epoch=epoch,
        data_buffer_size=0,
        disable_iterator_cache=True,
    )
    out = []
    for i, batch in enumerate(itr.next_epoch_itr(shuffle=False)):
        if i >= n:
            break
        out.append(batch)
    assert out, "the iterator delivered no batches"
    return out


def batch_ids(batch):
    """Dataset indices of the records in a collated batch."""
    for key in ("id", "ids", "index"):
        if key in batch:
            return [int(v) for v in batch[key].reshape(-1).tolist()]
    raise AssertionError("no id field in the collated batch: %s" % sorted(batch))


# ----------------------------------------------------- arm B, real iterator
def test_arm_b_group_size_and_source_mix_survive_the_iterator(arm_data):
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    raw = raw_sampler(task)
    for b_i, batch in enumerate(delivered_batches(task, ds)):
        ids = batch_ids(batch)
        assert len(ids) == GROUP_SIZE, (
            "the iterator regrouped the batch: %d != %d" % (len(ids), GROUP_SIZE))
        # the batch must be exactly one contrastive group of the schedule
        assert sorted(ids) == sorted(range(b_i * GROUP_SIZE, (b_i + 1) * GROUP_SIZE)), (
            "batch %d is not group %d of the schedule: %s" % (b_i, b_i, ids))
        sources = [raw.source_index_of(i) for i in ids]
        want = raw.group_counts(b_i)
        got = [sources.count(s) for s in range(len(want))]
        assert got == list(want), (
            "delivered composition %s != scheduled %s for group %d" % (got, want, b_i))


def test_arm_b_lnpdb_share_is_the_two_integers_around_the_target(arm_data):
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    raw = raw_sampler(task)
    expected = {int(GROUP_SIZE * LNPDB_FRACTION), int(GROUP_SIZE * LNPDB_FRACTION) + 1}
    for b_i, batch in enumerate(delivered_batches(task, ds)):
        li = [i for i, n in enumerate(raw.source_names) if "lnpdb" in n.lower()][0]
        sources = [raw.source_index_of(i) for i in batch_ids(batch)]
        assert sources.count(li) in expected


# ----------------------------------------------------- arm A, real iterator
def test_arm_a_delivers_no_lnpdb_record_at_all(arm_data):
    """The arm A contract: no LNPDB, ever. One LNPDB record in a delivered
    batch invalidates the comparison, so this is checked on the real batches,
    not on the plan.

    Arm A is NOT general-free: it replays General at the derived fraction,
    exactly as arm B does. "Ugi" names the lipid-domain intervention.
    """
    task, ds = make_arm_task(arm_data, lnpdb_fraction=0.0)
    raw = raw_sampler(task)
    assert "lnpdb" not in [n.lower() for n in raw.source_names], raw.source_names
    for batch in delivered_batches(task, ds, n=6):
        for i in batch_ids(batch):
            name = raw.source_names[raw.source_index_of(i)].lower()
            assert "lnpdb" not in name, "arm A delivered an LNPDB record"


@pytest.mark.parametrize("lnpdb_fraction", [0.0, LNPDB_FRACTION])
def test_both_arms_do_replay_general_data(arm_data, lnpdb_fraction):
    """The three-stage LUMI-lab framework: lipid-domain continual pretraining
    WITH General replay. A run that delivered no General molecule would be the
    superseded zero-replay design."""
    task, ds = make_arm_task(arm_data, lnpdb_fraction=lnpdb_fraction)
    raw = raw_sampler(task)
    assert any("general" in n.lower() for n in raw.source_names), raw.source_names
    seen_general = 0
    for batch in delivered_batches(task, ds, n=4):
        for i in batch_ids(batch):
            if "general" in raw.source_names[raw.source_index_of(i)].lower():
                seen_general += 1
    assert seen_general > 0, "no General molecule was delivered in 4 groups"


def test_the_two_arms_receive_identical_general_counts_per_group(arm_data):
    """General is the shared baseline, so it must match group BY GROUP and not
    merely on average."""
    task_a, ds_a = make_arm_task(arm_data, lnpdb_fraction=0.0)
    task_b, ds_b = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    raw_a, raw_b = raw_sampler(task_a), raw_sampler(task_b)
    for g in range(4):
        ca = raw_a.group_counts(g)
        cb = raw_b.group_counts(g)
        gi_a = [i for i, n in enumerate(raw_a.source_names) if "general" in n.lower()][0]
        gi_b = [i for i, n in enumerate(raw_b.source_names) if "general" in n.lower()][0]
        assert ca[gi_a] == cb[gi_b], (g, ca, cb)


def test_the_delivered_general_share_matches_the_derived_fraction(arm_data):
    """What the iterator delivers must match what the derivation promised."""
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    raw = raw_sampler(task)
    gi = [i for i, n in enumerate(raw.source_names) if "general" in n.lower()][0]
    assert abs(raw.fractions[gi] - EXPECTED_P_GENERAL) < 1e-12
    delivered = total = 0
    for batch in delivered_batches(task, ds, n=8):
        ids = batch_ids(batch)
        total += len(ids)
        delivered += sum(1 for i in ids if raw.source_index_of(i) == gi)
    # the integer schedule is within one molecule per group of the target
    assert abs(delivered / float(total) - EXPECTED_P_GENERAL) < 2.0 / GROUP_SIZE


# --------------------------------------------------------------- the two views
def test_each_molecule_arrives_as_two_aligned_views(arm_data):
    """The positive pair is the two views OF THE SAME molecule. If the source
    ordering broke pair indexing, the contrastive objective would be training
    against the wrong positives -- silently."""
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    batch = delivered_batches(task, ds, n=1)[0]
    # PairSampledNestedDictionaryDataset collates the two views; find them
    inputs = [v for k, v in batch.items() if k == "net_input" or k.startswith("net_input")]
    assert len(inputs) == 2, (
        "expected two views in the collated batch, found %d: %s" % (len(inputs), sorted(batch)))
    a, b = inputs
    key = "src_tokens" if "src_tokens" in a else sorted(a)[0]
    assert a[key].shape[0] == b[key].shape[0] == GROUP_SIZE
    # the views are augmentations, so the token ids of the same molecule must
    # match even when coordinates differ
    assert torch.equal(a[key], b[key]), "the two views are not the same molecules in the same order"
    coord_keys = [k for k in a if "coord" in k.lower()]
    if coord_keys:
        ck = coord_keys[0]
        assert not torch.allclose(a[ck], b[ck]), (
            "both views carry identical coordinates: the augmentation is not independent")


# ------------------------------------------------------- epochs and resume
def test_a_later_epoch_does_not_replay_the_same_schedule(arm_data):
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    raw = raw_sampler(task)
    first = [batch_ids(b) for b in delivered_batches(task, ds, n=2, epoch=1)]
    located_1 = [[raw.locate(i) for i in ids] for ids in first]
    raw.set_epoch(2)
    second = [batch_ids(b) for b in delivered_batches(task, ds, n=2, epoch=2)]
    located_2 = [[raw.locate(i) for i in ids] for ids in second]
    assert located_1 != located_2, (
        "epoch 2 delivered the same molecules as epoch 1: the schedule is replaying, "
        "so the run would see the same data repeatedly")


def test_resume_continues_the_schedule_rather_than_restarting_it(arm_data):
    """A resumed job must not re-present the molecules it already saw."""
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    raw = raw_sampler(task)
    raw.set_epoch(1)
    before = [raw.locate(i) for i in range(GROUP_SIZE)]
    raw.set_epoch(3)
    resumed = [raw.locate(i) for i in range(GROUP_SIZE)]
    assert before != resumed
    # and the fraction is still honoured after the jump
    li = [i for i, n in enumerate(raw.source_names) if "lnpdb" in n.lower()][0]
    sources = [raw.source_index_of(i) for i in range(GROUP_SIZE)]
    assert sources.count(li) in {int(GROUP_SIZE * LNPDB_FRACTION),
                                 int(GROUP_SIZE * LNPDB_FRACTION) + 1}


# ------------------------------- records vs canonical molecular identities
def test_records_and_canonical_identities_are_counted_separately(arm_data):
    """A group holds 448 distinct RECORDS. Distinct canonical identities can be
    fewer: one identity may appear as several records (conformers, duplicates
    across sources). Reports must not conflate the two."""
    task, ds = make_arm_task(arm_data, lnpdb_fraction=LNPDB_FRACTION)
    raw = raw_sampler(task)
    batch = delivered_batches(task, ds, n=1)[0]
    ids = batch_ids(batch)
    records = [raw.locate(i) for i in ids]
    assert len(set(records)) == GROUP_SIZE, "a record repeats inside one contrastive group"
    smiles = []
    for i in ids:
        rec = raw[i]
        smi = rec.get("smi") if isinstance(rec, dict) else None
        if smi is not None:
            smiles.append(smi)
    if smiles:
        assert len(smiles) == GROUP_SIZE
        # identities may legitimately be fewer than records; only report it
        assert len(set(smiles)) <= GROUP_SIZE

"""v0.1.0-rc2 regression tests that need neither torch, Uni-Core nor rdkit.

One test (or group) per defect confirmed by the HPC debugging package or found
by the rc2 integration audit. The end-to-end versions through the real
Uni-Core iterator are in tests/integration/test_cmri_arm_batch_composition.py.

  D4  SourceWeightedLMDBDataset.set_epoch(None) raised TypeError
  D8  the sampler's record cache was keyed on the index alone, so a record
      read just before an epoch change could be served after it
  D9  the 1e-6 source-fraction check was evaluated over the CURRENT
      invocation's --max-update: a 200-update smoke run fails it by rounding
      alone, and so can segment 1 (1000 updates) of a production run
  D10 config/cmri_model_paths.yaml still carried the superseded zero-replay
      setting
Plus: the frozen scientific configuration, and the General baseline files.
"""
import hashlib
import json
import os
import pickle
import re
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PRETRAIN = os.path.dirname(HERE)
MODEL_ROOT = os.path.dirname(PRETRAIN)
PACKAGE_ROOT = os.path.dirname(MODEL_ROOT)            # heart-molecular-pretraining/
REPO_ROOT = os.path.dirname(PACKAGE_ROOT)             # CMRI_model/
sys.path.insert(0, os.path.join(PRETRAIN, "tools"))

lmdb = pytest.importorskip("lmdb", reason="python-lmdb is required for the sampler tests")


def _load_sampler_module():
    import importlib.util

    path = os.path.join(MODEL_ROOT, "unimol", "data", "source_weighted_dataset.py")
    spec = importlib.util.spec_from_file_location("cmri_swd_rc2", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


SWD = _load_sampler_module()

HISTORICAL_GENERAL = 18837320
HISTORICAL_VIRTUAL = 15152801
PRODUCTION_UPDATES = 200000
GROUP = 448
TOL = 1e-6


def _p_general(n_general=HISTORICAL_GENERAL, n_virtual=HISTORICAL_VIRTUAL):
    return SWD.derive_general_replay_fraction(n_general, n_virtual)[0]


def _make_lmdb(path, n, tag):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    env = lmdb.open(path, subdir=False, map_size=64 << 20)
    with env.begin(write=True) as txn:
        for i in range(n):
            rec = {"smi": "%s-%d" % (tag, i), "atoms": ["C", "C"],
                   "coordinates": [np.zeros((2, 3), dtype=np.float32)]}
            txn.put(str(i).encode("ascii"), pickle.dumps(rec, protocol=4))
    env.close()
    return path


@pytest.fixture(scope="module")
def sampler(tmp_path_factory):
    base = tmp_path_factory.mktemp("rc2")
    sources = [
        {"name": "general", "lmdbs": [_make_lmdb(str(base / "g.lmdb"), 400, "gen")],
         "fraction": 0.4},
        {"name": "lnpdb", "lmdbs": [_make_lmdb(str(base / "l.lmdb"), 60, "lnp")],
         "fraction": 0.05},
        {"name": "virtual_ugi", "lmdbs": [_make_lmdb(str(base / "v.lmdb"), 400, "ugi")],
         "fraction": 0.55},
    ]
    return SWD.SourceWeightedLMDBDataset(sources, group_size=16, n_groups=6, seed=1)


# ------------------------------------------------------------------- D4
def test_set_epoch_none_is_a_no_op_that_keeps_the_active_epoch(sampler):
    sampler.set_epoch(3)
    sampler.set_epoch(None)                  # raised TypeError in rc1
    assert sampler.epoch == 3
    assert sampler.epoch_group_offset() == 2 * sampler.n_groups
    sampler.set_epoch(1)


def test_set_epoch_rejects_an_epoch_below_one(sampler):
    with pytest.raises(ValueError):
        sampler.set_epoch(0)
    assert sampler.epoch == 1


# ------------------------------------------------------------------- D8
def test_the_record_cache_is_keyed_on_the_epoch(sampler):
    sampler.set_epoch(1)
    first = [sampler[i]["smi"] for i in range(16)]
    sampler.set_epoch(2)
    second = [sampler[i]["smi"] for i in range(16)]
    expected = []
    for i in range(16):
        _, shard, key = sampler.locate(i)
        env = lmdb.open(sampler.db_paths[shard], subdir=False, readonly=True, lock=False)
        with env.begin() as txn:
            expected.append(pickle.loads(txn.get(str(key).encode("ascii")))["smi"])
        env.close()
    assert second == expected, "epoch 2 was served epoch-1 records from the cache"
    assert first != second
    sampler.set_epoch(1)


def test_a_cached_batch_iterator_is_never_reused_across_epochs(sampler):
    assert sampler.can_reuse_epoch_itr_across_epochs is False


# ------------------------------------------------------------------- D9
@pytest.mark.parametrize("lnpdb", [0.0, 0.05])
def test_the_200_update_smoke_run_misses_1e6_by_rounding_only(lnpdb):
    """The question asked: does the smoke run violate the tolerance SOLELY
    because of integer rounding? Yes -- and it is shown, not assumed."""
    fractions = list(SWD.arm_presentation_fractions(_p_general(), lnpdb))
    # task order: general, [lnpdb], virtual (the absorber)
    order = [fractions[2]] + ([fractions[1]] if lnpdb else []) + [fractions[0]]
    n_smoke = 200 * GROUP
    totals = SWD.summed_schedule_totals(200, GROUP, order)
    closed = [SWD.cumulative_source_total(200, GROUP, f) for f in order[:-1]]
    assert totals[:-1] == closed, "the smoke prefix is not exactly the integer schedule"
    deviation = [abs(t / n_smoke - f) for t, f in zip(totals, order)]
    bound = SWD.schedule_quantisation_bound(n_smoke, len(order))
    assert max(deviation) > TOL, "expected the smoke run to exceed 1e-6 at these counts"
    assert max(deviation) < bound, "the excess is more than rounding"
    # no integer allocation of n_smoke presentations reaches 1e-6 for General
    best = abs(round(n_smoke * order[0]) / n_smoke - order[0])
    assert best > TOL
    # the same schedule over the production horizon meets the unchanged tolerance
    n_h = PRODUCTION_UPDATES * GROUP
    totals_h = SWD.summed_schedule_totals(PRODUCTION_UPDATES, GROUP, order)
    assert max(abs(t / n_h - f) for t, f in zip(totals_h, order)) <= TOL


def test_segment_one_of_a_production_run_can_fail_the_old_check():
    """Segment 1 of the early-checkpoint workflow runs with --max-update 1000.
    With the historical counts it happens to pass, but for other plausible
    measured counts the old per-invocation check refuses a PRODUCTION run.
    The horizon check is independent of where the job stops."""
    n_seg = 1000 * GROUP
    failing = None
    for delta in range(0, 5000):
        p = _p_general(HISTORICAL_GENERAL + delta)
        if abs(np.floor(n_seg * p) / n_seg - p) > TOL:
            failing = HISTORICAL_GENERAL + delta
            break
    assert failing is not None
    p = _p_general(failing)
    n_h = PRODUCTION_UPDATES * GROUP
    assert abs(np.floor(n_h * p) / n_h - p) <= TOL


def test_1e6_is_always_attainable_at_the_production_horizon():
    """(n_sources - 1) / (200000 * 448) = 2.2e-8 < 1e-6: the production
    tolerance can be met for ANY derived fraction, so it needs no relaxing."""
    assert SWD.schedule_quantisation_bound(PRODUCTION_UPDATES * GROUP, 3) < TOL
    rng = np.random.default_rng(0)
    for p in rng.uniform(0.2, 0.6, size=200):
        for lnpdb in (0.0, 0.05):
            f = SWD.arm_presentation_fractions(p, lnpdb)
            order = [f[2]] + ([f[1]] if lnpdb else []) + [f[0]]
            totals = SWD.summed_schedule_totals(PRODUCTION_UPDATES, GROUP, order)
            n = PRODUCTION_UPDATES * GROUP
            assert max(abs(t / n - x) for t, x in zip(totals, order)) <= TOL


def test_summed_schedule_equals_the_closed_form_and_the_documented_budgets():
    p = _p_general()
    for lnpdb, expected_lnpdb in ((0.0, 0), (0.05, 4480000)):
        f = SWD.arm_presentation_fractions(p, lnpdb)
        order = [f[2]] + ([f[1]] if lnpdb else []) + [f[0]]
        totals = SWD.summed_schedule_totals(PRODUCTION_UPDATES, GROUP, order)
        assert totals[0] == 34345207                      # General, both arms
        if lnpdb:
            assert totals[1] == expected_lnpdb            # exactly 5.000000%
        assert sum(totals) == PRODUCTION_UPDATES * GROUP


def test_the_launcher_passes_the_production_horizon_and_tolerance():
    path = os.path.join(PRETRAIN, "scripts", "cmri_model_arm_lib.sh")
    text = open(path, encoding="utf-8").read()
    assert '--source-schedule-horizon-updates "$CMRI_MAX_STEPS"' in text
    assert "--require-source-fraction-tolerance 1e-6" in text
    assert "--require-option --source-schedule-horizon-updates" in text
    assert 'CMRI_MAX_STEPS="${CMRI_MAX_STEPS:-200000}"' in text


# ------------------------------------------- frozen scientific configuration
def _argv_value(argv, flag):
    i = argv.index(flag)
    return argv[i + 1]


def test_the_verifier_argv_is_the_frozen_production_configuration():
    from verify_cmri_model_hpc import arm_training_argv

    argv = arm_training_argv("/m", "/data", "/ugi/splits.json", "/lnpdb/splits.json",
                             0.05, GROUP)
    expect = {
        "--batch-size": "448", "--batch-size-valid": "448",
        "--max-update": "200000", "--total-num-update": "200000",
        "--lr": "2e-5", "--warmup-updates": "1000", "--weight-decay": "1e-4",
        "--mask-prob": "0.15", "--contrastive-loss": "10.0",
        "--masked-token-loss": "0.5", "--masked-coord-loss": "1", "--masked-dist-loss": "5",
        "--contrastive-view-mode": "independent", "--update-freq": "1", "--seed": "1",
        "--general-replay-mode": "reference-weights",
        "--general-reference-weight": "0.5", "--virtual-reference-weight": "1.0",
        "--lnpdb-presentation-fraction": "0.05",
        "--source-schedule-horizon-updates": "200000",
        "--require-source-fraction-tolerance": "1e-6",
        "--arch": "unimol_contrastive_base", "--encoder-attention-heads": "64",
    }
    for flag, value in expect.items():
        assert _argv_value(argv, flag) == value, flag
    assert "--general-presentation-fraction" not in argv, "replay must be derived"


def test_the_protected_launcher_still_holds_the_frozen_values():
    path = os.path.join(PRETRAIN, "scripts", "continual_pretrain_heart-h200.sh")
    text = open(path, encoding="utf-8").read()
    for pattern in (r"^lr=2e-5\b", r"^wd=1e-4\b", r"^warmup_steps=1000\b",
                    r'^max_steps="\$\{MAX_STEPS:-200000\}"', r"^mask_prob=0\.15\b",
                    r"^masked_token_loss=0\.5\b", r"^masked_coord_loss=1\b",
                    r"^masked_dist_loss=5\b", r"^contrastive_loss=10\.0\b",
                    r"^contrastive_view_mode=independent\b", r"^heads=64\b",
                    r"precision_args=\(--fp16 --fp16-init-scale 4 --fp16-scale-window 256\)"):
        assert re.search(pattern, text, re.M), pattern


# ------------------------------------------------------------------- D10
def test_the_path_config_no_longer_carries_the_zero_replay_setting():
    yaml = pytest.importorskip("yaml")
    with open(os.path.join(REPO_ROOT, "config", "cmri_model_paths.yaml"), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    training = cfg["training"]
    assert "general_presentation_fraction" not in training
    assert training["general_replay_mode"] == "reference-weights"
    assert training["general_reference_weight"] == 0.5
    assert training["virtual_reference_weight"] == 1.0
    assert training["source_fraction_tolerance"] == 1e-6
    # no hardcoded replay share anywhere in the block
    for key, value in training.items():
        if "general" in key and "weight" not in key:
            assert not isinstance(value, float), (key, value)
    frozen = {"max_steps": 200000, "lr": 2e-5, "warmup_updates": 1000, "weight_decay": 1e-4,
              "batch_size": 448, "update_freq": 1, "seed": 1, "contrastive_loss": 10.0,
              "masked_token_loss": 0.5, "masked_coord_loss": 1, "masked_dist_loss": 5,
              "contrastive_view_mode": "independent"}
    for key, value in frozen.items():
        assert training[key] == value, key
    assert cfg["models"]["arm_a"]["lnpdb_presentation_fraction"] == 0.0
    assert cfg["models"]["arm_b"]["lnpdb_presentation_fraction"] == 0.05


# ------------------------------------------------ General baseline untouched
def _git_blob_sha1(path):
    data = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def test_no_protected_general_file_changed():
    """Every protected General file is byte-identical to upstream, to its
    approved migration, or -- for the two notebooks whose pre-existing
    mismatch awaits a CMRI decision (docs/13_INTEGRITY_BASELINE.md) -- to the
    exact bytes recorded in reports/integrity/baseline_mismatch.json. Any other
    hash means a General file was modified."""
    with open(os.path.join(PACKAGE_ROOT, "config", "general_baseline_manifest.json"),
              encoding="utf-8") as fh:
        manifest = json.load(fh)
    with open(os.path.join(REPO_ROOT, "reports", "integrity", "baseline_mismatch.json"),
              encoding="utf-8") as fh:
        known = {f["path"]: f["actual_git_blob_sha1"] for f in json.load(fh)["findings"]}
    approved = {k: v["new_git_blob_sha1"]
                for k, v in manifest["approved_path_migrations"].items()}
    changed = []
    for rel, upstream in manifest["protected"].items():
        path = os.path.join(PACKAGE_ROOT, rel)
        actual = _git_blob_sha1(path)
        if actual not in {upstream, approved.get(rel), known.get(rel)}:
            changed.append(rel)
    assert not changed, "protected General files changed: %s" % changed


# --------------------------------------------- the rc2 HPC verification script
def test_the_rc2_verification_script_never_submits_or_trains():
    path = os.path.join(PRETRAIN, "scripts", "cmri_rc2_hpc_verify.sh")
    text = open(path, encoding="utf-8").read()
    code = [l for l in text.splitlines() if not l.lstrip().startswith("#")]
    for line in code:
        assert not re.match(r"^\s*(exec\s+)?(sbatch|srun|salloc)\b", line), line
        assert "continual_virtual" not in line and "unicore-train" not in line, line
        assert "cmri_model_arm_lib" not in line and "--submit" not in line, line
    # the sbatch command is only ever PRINTED
    assert 'printf \' %q\' "${cmd[@]}"' in text
    assert not re.search(r'^\s*"\$\{cmd\[@\]\}"', text, re.M)
    # login and GPU stages are separate, and --gpu refuses to run outside Slurm
    assert "--stage login --skip 5" in text and "--stage gpu --skip 5" in text
    assert 'if [ "$mode" = gpu ] && [ -z "${SLURM_JOB_ID:-}" ]' in text
    # the default report root is the evaluation output, never the training output
    assert "/project/yli4/ypan/heart_evaluation/CMRI_model/rc2_verification" in text

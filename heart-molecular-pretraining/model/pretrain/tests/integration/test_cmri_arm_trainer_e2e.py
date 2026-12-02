"""The REAL Uni-Core trainer (unicore-train) on the CMRI_model arm task.

Run with the production argv (``verify_cmri_model_hpc.arm_training_argv``),
shrunk only where a CPU must: a 2-layer encoder, fp32, no workers, and a
5-group virtual epoch so the 7-update run crosses an epoch boundary.
``--max-update 7`` with ``--source-schedule-horizon-updates 200000`` is
exactly the shape of a smoke run / segment 1 of the early-checkpoint workflow.

What is asserted
----------------
* both arms train, validate on every configured subset, save, and cross an
  epoch boundary under the trainer's own epoch handling;
* the 1e-6 tolerance is checked over the 200000-update horizon while the run
  stops at 7 (the smoke-run regression);
* RESUME: 6 updates (already in epoch 2), stop, resume from
  checkpoint_last.pt to 7 in a NEW process gives weights bit-identical to an
  uninterrupted 7-update run. The weights depend on every molecule seen, so
  the resumed job -- which rebuilds the task, the wrappers (each calling
  set_epoch(None)) and the iterator from the checkpoint state -- must deliver
  the same epoch-2 groups as the uninterrupted one.
"""
import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("unicore")
pytest.importorskip("rdkit")

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
PRETRAIN_DIR = os.path.dirname(TESTS_DIR)
MODEL_ROOT = os.path.dirname(PRETRAIN_DIR)
sys.path.insert(0, os.path.join(PRETRAIN_DIR, "tools"))
sys.path.insert(0, HERE)
sys.path.insert(0, TESTS_DIR)

from test_cmri_arm_batch_composition import (  # noqa: E402
    HISTORICAL_GENERAL_RECORDS, HISTORICAL_VIRTUAL_RECORDS, _build_sources)

GROUP = 8
CPU_SHRINK = ["--cpu", "--encoder-layers", "2", "--encoder-embed-dim", "64",
              "--encoder-ffn-embed-dim", "128", "--encoder-attention-heads", "4",
              "--num-workers", "0", "--max-valid-steps", "1", "--warmup-updates", "1",
              "--lr", "1e-4", "--source-virtual-epoch-groups", "5", "--allow-smoke-lipid-data",
              "--max-invalid-smiles-fraction", "1.0"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return _build_sources(str(tmp_path_factory.mktemp("cmri_e2e")), n_general=24,
                          n_virtual=24, n_lnpdb=12, per_shard=10)


def command(data, save_dir, fraction, max_update):
    from verify_cmri_model_hpc import arm_training_argv

    argv = arm_training_argv(MODEL_ROOT, data["general"], data["virtual_splits"],
                             data["lnpdb_splits"] if fraction else None, fraction, GROUP,
                             general_records=HISTORICAL_GENERAL_RECORDS,
                             virtual_records=HISTORICAL_VIRTUAL_RECORDS)
    argv[argv.index("--user-dir") + 1] = "./unimol"
    valid = "valid,valid_general" + (",valid_lnpdb" if fraction else "")
    return ([sys.executable, os.path.join(TESTS_DIR, "unicore_train_entry.py")] + argv
            + CPU_SHRINK
            + ["--max-update", str(max_update), "--save-interval-updates", "3",
               "--validate-interval-updates", "3", "--valid-subset", valid,
               "--save-dir", save_dir, "--tmp-save-dir", save_dir, "--no-epoch-checkpoints",
               "--source-mixture-report", os.path.join(save_dir, "source_mixture_report.json"),
               "--log-interval", "1", "--log-format", "simple"])


def run(cmd):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.run(cmd, cwd=MODEL_ROOT, env=env, capture_output=True, text=True,
                       timeout=1800)
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-6000:]
    return out


def weights(path):
    return torch.load(path, map_location="cpu", weights_only=False)["model"]


@pytest.mark.parametrize("fraction", [0.0, 0.25])
def test_trainer_crosses_an_epoch_and_resumes_bit_identically(data, tmp_path, fraction):
    straight = str(tmp_path / "straight")
    resumed = str(tmp_path / "resumed")
    out = run(command(data, straight, fraction, 7))
    assert "num_updates=7" in out or "num_updates 7" in out or "| 7 |" in out or \
        os.path.isfile(os.path.join(straight, "checkpoint_last.pt"))
    ckpt = torch.load(os.path.join(straight, "checkpoint_last.pt"), map_location="cpu",
                      weights_only=False)
    assert ckpt["optimizer_history"][-1]["num_updates"] == 7
    assert ckpt["extra_state"]["train_iterator"]["epoch"] == 2, \
        "7 updates over a 5-group virtual epoch must end in epoch 2"
    for subset in ["valid", "valid_general"] + (["valid_lnpdb"] if fraction else []):
        assert "valid on '%s' subset" % subset in out, subset

    report = json.load(open(os.path.join(straight, "source_mixture_report.json"),
                            encoding="utf-8"))["train"]
    check = report["schedule_check"]
    assert check["tolerance"] == 1e-6
    assert check["horizon_groups"] == 200000
    assert check["this_invocation_groups"] == 7 and check["this_invocation_is_prefix"]
    assert ("lnpdb" in report["requested_fractions"] and
            report["requested_fractions"]["lnpdb"] == fraction)

    run(command(data, resumed, fraction, 6))
    first = torch.load(os.path.join(resumed, "checkpoint_last.pt"), map_location="cpu",
                       weights_only=False)
    assert first["optimizer_history"][-1]["num_updates"] == 6
    assert first["extra_state"]["train_iterator"]["epoch"] == 2
    out2 = run(command(data, resumed, fraction, 7))
    assert "loaded checkpoint" in out2.lower()
    a = weights(os.path.join(straight, "checkpoint_last.pt"))
    b = weights(os.path.join(resumed, "checkpoint_last.pt"))
    assert a.keys() == b.keys()
    diff = [k for k in a if not torch.equal(a[k], b[k])]
    assert not diff, "resumed run diverged from the uninterrupted run in %d tensors" % len(diff)

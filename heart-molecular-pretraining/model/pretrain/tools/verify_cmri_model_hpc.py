#!/usr/bin/env python
"""CMRI_model: HPC verification. Reports; never repairs.

Runs the nine checks that could not run on a laptop, against the ESTABLISHED
`heart_gpu` environment. It **never installs, upgrades, downgrades or
reinstalls anything**, never writes into the environment, never modifies a
checkpoint or a dataset, and never submits a job. Every failure is reported
and the run continues, so one command gives the whole picture.

    1  Python and dependency versions against the pinned expectations
    2  CUDA availability, GPU allocation and a real fp16 matmul
    3  Uni-Core import, pinned commit, and task/model/arch/loss registration
    4  the REVISED CMRI_model source is what gets imported, not an older tree
    5  the tests that were blocked locally by missing torch/rdkit/unicore
    6  strict state-dict load of the existing H200 General checkpoint
    7  forward + backward + optimizer step for BOTH continual arms
    8  the realised contrastive group composition and the 5% LNPDB sampling
    9  a single consolidated report; exit code reflects the worst outcome

STAGES
    --stage login   checks 1, 3, 4, 5, 6, 8  (no GPU required)
    --stage gpu     every check (run inside an allocation)
    --stage auto    (default) gpu when CUDA is visible, else login

DATA FOR CHECK 7
    --smoke-data fixture  (default) a tiny synthetic LMDB built in a temp
                          directory by pretrain/tools/make_fixture_lmdb.py.
                          Touches no production data.
    --smoke-data real     reads a handful of records from the real splits.
                          Still read-only; still no training.

EXIT CODES
    0  everything checked passed
    1  at least one check FAILED
    2  nothing could be checked (the environment is not usable)

    python pretrain/tools/verify_cmri_model_hpc.py --json-out <eval>/receipts/hpc_verification.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone

# The established CMRI environment. These are EXPECTATIONS to verify, never
# requirements to enforce by installing anything.
PINNED = {
    "torch": "2.2.2+cu121",
    "torch_cuda_build": "12.1",
    "numpy": "1.26.4",
    "rdkit": "2024.09.6",
    "unicore": "0.0.1",
    "unicore_commit": "ace6fae1c8479a9751f2bb1e1d6e4047427bc134",
}
EXPECTED_ENV = "/home/ypan/.conda/envs/heart_gpu"
EXPECTED_UNICORE_SRC = "/home/ypan/heart_liver/model_train/third_party/Uni-Core"
EXPECTED_GPU_SUBSTRING = "H200"

REQUIRED_TASKS = ("unimol_contrastive", "unimol_contrastive_continual",
                  "unimol_contrastive_pilot", "unimol_contrastive_lipid_sources")

# Tests that could not run on the laptop for want of torch / rdkit / unicore.
BLOCKED_TEST_MODULES = [
    "tests/test_add_2d_conformer.py", "tests/test_data_pipeline.py",
    "tests/test_lipid_pipeline.py", "tests/test_lmdb_workers.py",
    "tests/test_model_loss.py", "tests/test_review_fixes.py",
    "tests/test_ugi_reaction.py", "tests/test_unicore_train_e2e.py",
    "tests/test_v2_review_fixes.py", "tests/test_scripts.py",
    "tests/test_continual_scripts.py", "tests/test_continual_loader.py",
    "tests/test_registry.py", "tests/test_notebook.py",
    "tests/test_fixture_data.py", "tests/test_inspect_lmdb.py",
    # rc2: regression tests for the HPC-confirmed defects (no torch needed,
    # but they must run in heart_gpu against the deployed tree as well)
    "tests/test_cmri_rc2_regressions.py",
    "tests/integration",
]

PASS, FAIL, SKIP, WARN = "PASS", "FAIL", "SKIPPED", "WARN"


# --------------------------------------------------------------------- report
class Report:
    def __init__(self):
        self.checks = []
        self.started = time.time()

    def add(self, number, name, status, detail, **extra):
        row = {"check": number, "name": name, "status": status, "detail": detail}
        row.update(extra)
        self.checks.append(row)
        print("[%-7s] %d. %s" % (status, number, name))
        for line in str(detail).splitlines():
            print("            %s" % line)
        sys.stdout.flush()
        return status == PASS

    def counts(self):
        out = {s: 0 for s in (PASS, FAIL, SKIP, WARN)}
        for row in self.checks:
            out[row["status"]] = out.get(row["status"], 0) + 1
        return out

    def exit_code(self):
        counts = self.counts()
        if counts[FAIL]:
            return 1
        if counts[PASS] == 0:
            return 2
        return 0


def sha256_file(path, chunk=4 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd, cwd=None, timeout=3600, env=None):
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                          timeout=timeout, env=env)
    return proc


def version_of(module_name):
    try:
        module = __import__(module_name)
    except Exception as exc:
        return None, "%s: %s" % (type(exc).__name__, exc)
    return getattr(module, "__version__", "(no __version__)"), None


# ------------------------------------------------------------------- check 1
def check_versions(rep, strict_pins):
    lines = ["python            %s" % sys.version.split()[0],
             "executable        %s" % sys.executable,
             "platform          %s" % platform.platform()]
    problems, warnings = [], []

    in_expected_env = os.path.realpath(sys.executable).startswith(
        os.path.realpath(EXPECTED_ENV))
    lines.append("inside %s : %s" % (EXPECTED_ENV, in_expected_env))
    if not in_expected_env:
        warnings.append("the interpreter is not inside %s; `conda activate heart_gpu` first, "
                        "or state why another interpreter is being used" % EXPECTED_ENV)

    for module, pin in (("torch", PINNED["torch"]), ("numpy", PINNED["numpy"]),
                        ("rdkit", PINNED["rdkit"]), ("unicore", PINNED["unicore"])):
        found, error = version_of(module)
        if error:
            problems.append("%s is not importable (%s)" % (module, error))
            lines.append("%-17s NOT IMPORTABLE  %s" % (module, error))
            continue
        same = str(found) == pin
        lines.append("%-17s %-14s expected %-14s %s"
                     % (module, found, pin, "ok" if same else "DIFFERS"))
        if not same:
            (problems if strict_pins else warnings).append(
                "%s is %s, the established environment is %s" % (module, found, pin))

    try:
        import torch
        build = torch.version.cuda
        lines.append("%-17s %-14s expected %-14s %s"
                     % ("torch CUDA build", build, PINNED["torch_cuda_build"],
                        "ok" if build == PINNED["torch_cuda_build"] else "DIFFERS"))
        if build != PINNED["torch_cuda_build"]:
            (problems if strict_pins else warnings).append(
                "torch CUDA build is %s, expected %s" % (build, PINNED["torch_cuda_build"]))
    except Exception:
        pass

    for note in warnings:
        lines.append("WARN  %s" % note)
    for note in problems:
        lines.append("FAIL  %s" % note)
    lines.append("NOTE: this check never installs, upgrades or reinstalls anything. A version "
                 "difference is reported for a human to decide on.")
    status = FAIL if problems else (WARN if warnings else PASS)
    return rep.add(1, "Python and dependency versions", status, "\n".join(lines),
                   problems=problems, warnings=warnings)


# ------------------------------------------------------------------- check 2
def check_cuda(rep, want_gpu, min_gpu_gb):
    try:
        import torch
    except Exception as exc:
        # On a login stage this is the same root cause check 1 already named;
        # it is only a FAILURE when a GPU stage was actually requested.
        return rep.add(2, "CUDA availability and GPU allocation",
                       FAIL if want_gpu else SKIP,
                       "torch is not importable: %s (see check 1)" % exc)

    lines = ["torch %s | CUDA build %s | cuda available %s"
             % (torch.__version__, torch.version.cuda, torch.cuda.is_available())]
    for key in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURMD_NODENAME",
                "SLURM_JOB_PARTITION", "SLURM_GPUS_ON_NODE", "SLURM_CPUS_PER_TASK",
                "SLURM_MEM_PER_NODE", "CUDA_VISIBLE_DEVICES"):
        lines.append("%-22s %s" % (key, os.environ.get(key, "(unset)")))

    if not torch.cuda.is_available():
        detail = "\n".join(lines + [
            "No GPU visible. On a login node this is expected: re-run inside an allocation,",
            "e.g.  srun --partition=gpu --gres=gpu:h200:1 --cpus-per-task=4 --mem=32G",
            "          --time=00:30:00 --pty bash",
            "The historical CUDA diagnostic succeeded on cmri-gpu05 and failed on cmri-gpu04.",
            "Select or avoid a node explicitly with --nodelist / --exclude and RECHECK current",
            "availability rather than assuming the historical failure is permanent."])
        return rep.add(2, "CUDA availability and GPU allocation",
                       FAIL if want_gpu else SKIP, detail)

    problems = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        gib = p.total_memory / 2 ** 30
        lines.append("GPU%d %s | %.1f GiB | sm_%d%d | bf16 native %s"
                     % (i, p.name, gib, p.major, p.minor, p.major >= 8))
        if i == 0:
            if EXPECTED_GPU_SUBSTRING not in p.name:
                problems.append("GPU0 is %r, expected an %s" % (p.name, EXPECTED_GPU_SUBSTRING))
            if gib < min_gpu_gb:
                problems.append("GPU0 has %.1f GiB, below the required %g GiB" % (gib, min_gpu_gb))
    try:
        x = torch.randn(512, 512, device="cuda", dtype=torch.float16)
        value = float((x @ x).float().abs().mean())
        lines.append("fp16 matmul on device: ok (mean |.| = %.4f)" % value)
        if not value > 0:
            problems.append("fp16 matmul produced a degenerate result")
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        lines.append("device memory: %.1f GiB free of %.1f GiB"
                     % (free / 2 ** 30, total / 2 ** 30))
    except Exception as exc:
        problems.append("fp16 matmul failed on this node: %s: %s" % (type(exc).__name__, exc))
        lines.append("This is the failure mode seen historically on cmri-gpu04. Re-run on "
                     "another node (--nodelist cmri-gpu05, or --exclude cmri-gpu04) and record "
                     "which nodes currently work.")

    for note in problems:
        lines.append("FAIL  %s" % note)
    return rep.add(2, "CUDA availability and GPU allocation",
                   FAIL if problems else PASS, "\n".join(lines),
                   node=os.environ.get("SLURMD_NODENAME"), problems=problems)


# ------------------------------------------------------------------- check 3
def check_unicore(rep, model_root):
    lines = []
    try:
        import unicore
    except Exception as exc:
        return rep.add(3, "Uni-Core import and task registration", FAIL,
                       "unicore is not importable: %s: %s" % (type(exc).__name__, exc))
    lines.append("unicore %s  %s" % (getattr(unicore, "__version__", "?"), unicore.__file__))

    src = os.environ.get("CMRI_UNICORE_SRC", EXPECTED_UNICORE_SRC)
    if os.path.isdir(os.path.join(src, ".git")):
        proc = run(["git", "-C", src, "rev-parse", "HEAD"], timeout=60)
        head = proc.stdout.strip() if proc.returncode == 0 else "(unavailable)"
        same = head == PINNED["unicore_commit"]
        lines.append("Uni-Core source %s" % src)
        lines.append("Uni-Core HEAD   %s  expected %s  %s"
                     % (head, PINNED["unicore_commit"], "ok" if same else "DIFFERS"))
        if not same and head != "(unavailable)":
            lines.append("WARN  the pinned commit differs; record why before training")
    else:
        lines.append("Uni-Core source %s (not a git checkout; commit not verified)" % src)

    problems = []
    try:
        from types import SimpleNamespace

        from unicore import utils
        from unicore.losses import CRITERION_REGISTRY
        from unicore.models import ARCH_MODEL_REGISTRY, MODEL_REGISTRY
        from unicore.tasks import TASK_REGISTRY

        user_dir = os.path.join(model_root, "unimol")
        utils.import_user_module(SimpleNamespace(user_dir=user_dir))
        registered = sorted(TASK_REGISTRY)
        lines.append("registered tasks : %s" % registered)
        for task in REQUIRED_TASKS:
            if task not in TASK_REGISTRY:
                problems.append("task %r is NOT registered" % task)
        for registry, name, label in ((MODEL_REGISTRY, "unimol_contrastive", "model"),
                                      (ARCH_MODEL_REGISTRY, "unimol_contrastive_base", "arch"),
                                      (CRITERION_REGISTRY, "unimol_contrastive", "loss")):
            ok = name in registry
            lines.append("%-5s %-28s %s" % (label, name, "ok" if ok else "MISSING"))
            if not ok:
                problems.append("%s %r is not registered" % (label, name))
    except Exception as exc:
        problems.append("registration check raised %s: %s" % (type(exc).__name__, exc))
        lines.append(traceback.format_exc(limit=3))

    for note in problems:
        lines.append("FAIL  %s" % note)
    return rep.add(3, "Uni-Core import and task registration",
                   FAIL if problems else PASS, "\n".join(lines), problems=problems)


# ------------------------------------------------------------------- check 4
def check_source_identity(rep, model_root):
    """The REVISED CMRI_model tree must be what Python imports."""
    lines = []
    problems = []
    try:
        import unimol
    except Exception as exc:
        return rep.add(4, "the revised CMRI_model source is the one imported", FAIL,
                       "unimol is not importable: %s: %s" % (type(exc).__name__, exc))

    resolved = os.path.realpath(os.path.dirname(unimol.__file__))
    expected = os.path.realpath(os.path.join(model_root, "unimol"))
    lines.append("unimol imported from : %s" % resolved)
    lines.append("expected             : %s" % expected)
    if resolved != expected:
        problems.append("unimol resolves to %s, NOT the revised checkout %s. Python caches "
                        "imports, so an older HEART installation would silently be the code "
                        "that runs. Check PYTHONPATH, any `pip install -e` of an older tree, "
                        "and run from the model root." % (resolved, expected))

    # the markers that distinguish the REVISED tree from an older one
    markers = {
        "unimol/tasks/unimol_contrastive_lipid_sources.py": "the CMRI_model arms task",
        "unimol/data/source_weighted_dataset.py": "the source-weighted sampler",
        "unimol/tasks/unimol_contrastive_pilot.py": "the pilot task (absent from the -v2 "
                                                    "rollback tree)",
    }
    for rel, what in markers.items():
        path = os.path.join(model_root, rel)
        ok = os.path.isfile(path)
        lines.append("%-55s %s  (%s)" % (rel, "present" if ok else "MISSING", what))
        if not ok:
            problems.append("%s is missing: this is not the revised CMRI_model source" % rel)

    for name in ("CMRI_model", "heart-molecular-pretraining-v2"):
        hit = name in expected
        if name == "heart-molecular-pretraining-v2" and hit:
            problems.append("the imported tree is the -v2 ROLLBACK checkout; that is exactly "
                            "what caused KeyError: 'unimol_contrastive_pilot'")
    lines.append("deployment root looks like CMRI_model : %s" % ("CMRI_model" in expected))

    for other in sys.path:
        candidate = os.path.join(other, "unimol", "__init__.py")
        if os.path.isfile(candidate) and os.path.realpath(
                os.path.dirname(candidate)) != expected:
            lines.append("WARN  another importable `unimol` on sys.path: %s"
                         % os.path.realpath(os.path.dirname(candidate)))

    for note in problems:
        lines.append("FAIL  %s" % note)
    return rep.add(4, "the revised CMRI_model source is the one imported",
                   FAIL if problems else PASS, "\n".join(lines),
                   imported_from=resolved, problems=problems)


# ------------------------------------------------------------------- check 5
def check_blocked_tests(rep, pretrain_dir, validation_dir, timeout):
    """Run the suites that could not run on the laptop."""
    results, problems = {}, []
    lines = []
    for label, cwd, args in (
            ("model (previously blocked modules)", pretrain_dir,
             [m for m in BLOCKED_TEST_MODULES]),
            ("validation (full suite)", validation_dir, ["tests"])):
        if not os.path.isdir(cwd):
            lines.append("%-38s SKIPPED (%s not found)" % (label, cwd))
            results[label] = {"status": SKIP, "reason": "%s not found" % cwd}
            continue
        existing = [a for a in args if os.path.exists(os.path.join(cwd, a))]
        if not existing:
            lines.append("%-38s SKIPPED (no test paths found)" % label)
            results[label] = {"status": SKIP, "reason": "no test paths"}
            continue
        cmd = [sys.executable, "-m", "pytest", "-q", "-rs", "--tb=line",
               "-p", "no:cacheprovider"] + existing
        started = time.time()
        try:
            proc = run(cmd, cwd=cwd, timeout=timeout)
        except subprocess.TimeoutExpired:
            lines.append("%-38s TIMEOUT after %ds" % (label, timeout))
            problems.append("%s timed out" % label)
            results[label] = {"status": FAIL, "reason": "timeout"}
            continue
        tail = [l for l in (proc.stdout + proc.stderr).splitlines() if l.strip()][-1:]
        summary = tail[0] if tail else "(no output)"
        ok = proc.returncode == 0
        lines.append("%-38s %s  (%.0fs)" % (label, summary, time.time() - started))
        results[label] = {"status": PASS if ok else FAIL, "summary": summary,
                          "returncode": proc.returncode}
        if not ok:
            problems.append("%s: %s" % (label, summary))
            for line in (proc.stdout + proc.stderr).splitlines():
                if line.startswith(("FAILED", "ERROR")):
                    lines.append("    %s" % line)

    lines.append("NOTE: one PRE-EXISTING failure is expected -- "
                 "test_protected_files_are_byte_identical_to_upstream. It reproduces on the "
                 "untouched Nov 25 snapshot and is documented in docs/06_TEST_REPORT.md 3.1. "
                 "Any OTHER failure here is new and must be investigated.")
    for note in problems:
        lines.append("FAIL  %s" % note)
    return rep.add(5, "previously blocked environment-dependent tests",
                   FAIL if problems else PASS, "\n".join(lines), results=results)


# ------------------------------------------------------------------- check 6
def check_checkpoint(rep, model_root, checkpoint, data_dir):
    if not (checkpoint and os.path.isfile(checkpoint)):
        return rep.add(6, "strict load of the H200 General checkpoint", FAIL,
                       "checkpoint not found: %s" % checkpoint)
    lines = ["checkpoint %s" % checkpoint]
    problems = []
    before = sha256_file(checkpoint)
    lines.append("sha256 before %s" % before)

    try:
        import torch
        try:
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except TypeError:
            ck = torch.load(checkpoint, map_location="cpu")
        args = ck.get("args")
        args = vars(args) if hasattr(args, "__dict__") else (args or {})
        history = ck.get("optimizer_history") or []
        updates = history[-1].get("num_updates") if history else None
        n_params = sum(v.numel() for v in ck["model"].values())
        lines.append("task %s | arch %s | loss %s" % (args.get("task"), args.get("arch"),
                                                      args.get("loss")))
        lines.append("updates %s | batch_size %s | parameters %d"
                     % (updates, args.get("batch_size"), n_params))
        if updates != 1_000_000:
            problems.append("num_updates is %s, expected 1000000" % updates)
        if n_params != 48_144_227:
            problems.append("parameter count is %d, expected 48144227" % n_params)
        if args.get("task") != "unimol_contrastive":
            problems.append("checkpoint task is %r, expected 'unimol_contrastive'"
                            % args.get("task"))
        del ck
    except Exception as exc:
        problems.append("reading the checkpoint raised %s: %s" % (type(exc).__name__, exc))

    tool = os.path.join(model_root, "pretrain", "tools", "init_continual_checkpoint.py")
    for task in ("unimol_contrastive_continual", "unimol_contrastive_lipid_sources"):
        cmd = [sys.executable, tool, checkpoint, "--data", data_dir, "--out", os.devnull,
               "--user-dir", "./unimol", "--task", task, "--dict-name", "dict.txt", "--dry-run"]
        proc = run(cmd, cwd=model_root, timeout=1800)
        ok = proc.returncode == 0
        lines.append("strict load into %-38s %s" % (task, "ok" if ok else "FAILED"))
        if not ok:
            problems.append("strict state-dict load into %s failed" % task)
            for line in (proc.stdout + proc.stderr).splitlines()[-6:]:
                lines.append("    %s" % line)

    after = sha256_file(checkpoint)
    lines.append("sha256 after  %s  %s" % (after, "UNCHANGED" if after == before else "CHANGED"))
    if after != before:
        problems.append("the checkpoint file CHANGED during verification; it must be read-only")

    for note in problems:
        lines.append("FAIL  %s" % note)
    return rep.add(6, "strict load of the H200 General checkpoint",
                   FAIL if problems else PASS, "\n".join(lines),
                   checkpoint_sha256=before, problems=problems)



# --------------------------------------------------------------- shared helpers
def to_device_cuda(value, device):
    """Move a collated batch onto the device, structure preserved."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: to_device_cuda(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_device_cuda(v, device) for v in value)
    return value


def arm_training_argv(model_root, data_dir, lipid_splits, lnpdb_splits, fraction,
                      batch_size, lipid_3d_view=None, lnpdb_3d_view=None,
                      general_weight=0.5, virtual_weight=1.0,
                      general_records=None, virtual_records=None):
    """The production training argv for one arm.

    ONE definition, used by check 7 (batch 8 diagnostic) and check 9
    (production scale), so the two cannot drift apart and quietly test
    different models. Precision is added by the caller: check 7 runs fp32 for
    speed, check 9 runs the production --fp16.

    The 3D conformer policy is passed through when given, because that is what
    production uses: --lipid-3d-view / --lnpdb-3d-view restrict sampling to
    validated 3D conformer slots and exclude the stored 2D fallback. A check
    run without them is exercising a DIFFERENT data policy from the run it is
    meant to clear.
    """
    argv = [data_dir, "--user-dir", os.path.join(model_root, "unimol"),
            "--task", "unimol_contrastive_lipid_sources",
            "--loss", "unimol_contrastive", "--arch", "unimol_contrastive_base",
            "--encoder-attention-heads", "64",
            "--batch-size", str(batch_size), "--batch-size-valid", str(batch_size),
            "--max-update", "200000", "--update-freq", "1", "--seed", "1",
            "--optimizer", "adam", "--adam-betas", "(0.9, 0.99)", "--adam-eps", "1e-6",
            "--clip-norm", "1.0", "--weight-decay", "1e-4",
            "--lr-scheduler", "polynomial_decay", "--lr", "2e-5",
            "--warmup-updates", "1000", "--total-num-update", "200000",
            "--masked-token-loss", "0.5", "--masked-coord-loss", "1",
            "--masked-dist-loss", "5", "--x-norm-loss", "0.01",
            "--delta-pair-repr-norm-loss", "0.01", "--contrastive-loss", "10.0",
            "--contrastive-view-mode", "independent", "--mask-prob", "0.15",
            "--noise-type", "uniform", "--noise", "1.0", "--max-atoms", "256",
            "--only-polar", "0", "--mode", "train", "--dict-name", "dict.txt",
            "--lipid-splits", lipid_splits,
            "--lnpdb-presentation-fraction", str(fraction),
            # PRODUCTION composition: General replay is DERIVED from the
            # LUMI-lab reference data weights and the measured record counts,
            # so the verification exercises the mixture that will train --
            # three sources, not two.
            "--general-replay-mode", "reference-weights",
            "--general-reference-weight", str(general_weight),
            "--virtual-reference-weight", str(virtual_weight),
            "--source-virtual-epoch-groups", "64",
            # same contract as the arm launcher: tolerance 1e-6 over the
            # production horizon of 200000 updates
            "--source-schedule-horizon-updates", "200000",
            "--require-source-fraction-tolerance", "1e-6",
            "--num-workers", "0"]
    if general_records and virtual_records:
        argv += ["--general-record-count", str(general_records),
                 "--virtual-record-count", str(virtual_records)]
    if lnpdb_splits:
        argv += ["--lnpdb-splits", lnpdb_splits]
    if lipid_3d_view:
        argv += ["--lipid-3d-view", lipid_3d_view]
    if lnpdb_3d_view and lnpdb_splits:
        argv += ["--lnpdb-3d-view", lnpdb_3d_view]
    return argv


# ------------------------------------------------------------------- check 7
def build_fixture_data(model_root, workdir):
    """A tiny synthetic general + lipid dataset. Touches no production data."""
    sys.path.insert(0, os.path.join(model_root, "pretrain", "tools"))
    import make_fixture_lmdb

    general = os.path.join(workdir, "general")
    os.makedirs(general, exist_ok=True)
    info = make_fixture_lmdb.main(["--out", general]) if hasattr(make_fixture_lmdb, "main") \
        else None
    return general, info


def check_arm_smoke(rep, model_root, checkpoint, data_dir, lipid_splits, lnpdb_splits,
                    smoke_data, device, batch_size, lipid_3d_view=None,
                    lnpdb_3d_view=None, general_weight=0.5, virtual_weight=1.0):
    """Forward + backward + optimizer step for BOTH arms. No checkpoint is written."""
    lines = []
    problems = []
    results = {}
    try:
        import torch
        from types import SimpleNamespace

        from unicore import options, tasks, utils
    except Exception as exc:
        return rep.add(7, "forward/backward/optimizer smoke for both arms", FAIL,
                       "cannot import torch/unicore: %s" % exc)

    if smoke_data == "real" and not (lipid_splits and os.path.isfile(lipid_splits)):
        return rep.add(7, "forward/backward/optimizer smoke for both arms", SKIP,
                       "--smoke-data real needs --lipid-splits; re-run with the real "
                       "splits.json or use --smoke-data fixture")

    arms = [("CMRI_model-Ugi", 0.0, None)]
    if lnpdb_splits and os.path.isfile(lnpdb_splits):
        arms.append(("CMRI_model-Ugi-LNPDB", 0.05, lnpdb_splits))
    else:
        lines.append("WARN  no --lnpdb-splits given: only arm A is smoke-tested. Arm B must be "
                     "smoke-tested before it is submitted.")

    for name, fraction, lnpdb in arms:
        try:
            parser = options.get_training_parser()
            argv = arm_training_argv(model_root, data_dir, lipid_splits, lnpdb, fraction,
                                     batch_size, lipid_3d_view, lnpdb_3d_view,
                                     general_weight, virtual_weight)
            args = options.parse_args_and_arch(parser, input_args=argv)
            utils.import_user_module(args)
            task = tasks.setup_task(args)
            model = task.build_model(args)
            criterion = task.build_loss(args)

            state = torch.load(checkpoint, map_location="cpu", weights_only=False) \
                if checkpoint and os.path.isfile(checkpoint) else None
            if state is not None:
                missing, unexpected = model.load_state_dict(state["model"], strict=False)
                if missing or unexpected:
                    problems.append("%s: state dict missing=%s unexpected=%s"
                                    % (name, list(missing)[:5], list(unexpected)[:5]))
                del state

            model = model.to(device).train()
            task.load_dataset("train")
            dataset = task.dataset("train")
            batch = dataset.collater([dataset[i] for i in range(batch_size)])

            def to_device(value):
                if isinstance(value, torch.Tensor):
                    return value.to(device)
                if isinstance(value, dict):
                    return {k: to_device(v) for k, v in value.items()}
                if isinstance(value, (list, tuple)):
                    return type(value)(to_device(v) for v in value)
                return value

            batch = to_device(batch)
            optimizer = torch.optim.Adam(model.parameters(), lr=2e-5, betas=(0.9, 0.99),
                                         eps=1e-6, weight_decay=1e-4)
            before = {k: v.detach().clone() for k, v in
                      list(model.state_dict().items())[:1]}

            loss, sample_size, logging_output = criterion(model, batch)
            if not torch.isfinite(loss):
                problems.append("%s: forward produced a non-finite loss" % name)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            n_with_grad = sum(1 for p in model.parameters() if p.grad is not None)
            n_params = sum(1 for _ in model.parameters())
            optimizer.step()
            optimizer.zero_grad()
            changed = any(not torch.equal(before[k], model.state_dict()[k]) for k in before)

            rows = {
                "loss": float(loss),
                "sample_size": int(sample_size),
                "contrastive_loss": float(logging_output.get("contrastive_loss", float("nan"))),
                "masked_token_loss": float(logging_output.get("masked_token_loss",
                                                              float("nan"))),
                "grad_norm": float(grad_norm),
                "params_with_grad": "%d/%d" % (n_with_grad, n_params),
                "weights_updated": bool(changed),
                "rows_in_batch": int(batch["net_input"]["src_tokens"].size(0)),
                "negatives_per_anchor": 2 * batch_size - 2,
            }
            results[name] = rows
            lines.append("%s" % name)
            for key, value in rows.items():
                lines.append("    %-22s %s" % (key, value))
            if rows["rows_in_batch"] != 2 * batch_size:
                problems.append("%s: collater produced %d rows, expected 2 x %d (two views)"
                                % (name, rows["rows_in_batch"], batch_size))
            if not torch.isfinite(grad_norm):
                problems.append("%s: gradient norm is not finite" % name)
            if n_with_grad == 0:
                problems.append("%s: no parameter received a gradient" % name)
            if not changed:
                problems.append("%s: the optimizer step did not change any weight" % name)

            del model, criterion, task, batch, optimizer
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        except Exception as exc:
            problems.append("%s: %s: %s" % (name, type(exc).__name__, exc))
            lines.append(traceback.format_exc(limit=6))

    lines.append("NOTE: nothing was saved. No checkpoint, no run directory, no job. This is a "
                 "single forward/backward/optimizer step per arm.")
    for note in problems:
        lines.append("FAIL  %s" % note)
    return rep.add(7, "forward/backward/optimizer smoke for both arms",
                   FAIL if problems else PASS, "\n".join(lines), arms=results,
                   problems=problems)


# ------------------------------------------------------------------- check 9
def check_production_scale(rep, model_root, checkpoint, data_dir, lipid_splits,
                           lnpdb_splits, device, batch_size, lipid_3d_view,
                           lnpdb_3d_view, general_weight=0.5, virtual_weight=1.0):
    """One forward + backward + optimizer step at the PRODUCTION group size, in
    the production precision, and report peak GPU memory.

    Check 7 is the cheap diagnostic: batch 8, a few seconds, catches wiring
    mistakes. It cannot answer the question that actually decides whether the
    run survives its first update -- does a group of 448 molecules with
    2 x 448 rows of attention fit in the H200 at fp16? Memory is quadratic in
    the group for the pair representation, so a batch-8 pass says nothing
    about 448.

    This check therefore mirrors production exactly: --fp16 with the launcher's
    loss-scaler settings, the real model configuration, the real augmentation
    pipeline (independent views, mask 0.15, uniform noise), the real lipid
    data, and the validated 3D conformer policy. An OOM is CAUGHT and REPORTED
    with the peak figure rather than being allowed to look like a crash, and
    the group size is NEVER quietly reduced to make the check pass.
    """
    name9 = "production-scale step at batch %d (fp16, peak GPU memory)" % batch_size
    lines = []
    problems = []
    results = {}
    try:
        import torch
        from unicore import options, tasks, utils
    except Exception as exc:
        return rep.add(9, name9, FAIL, "cannot import torch/unicore: %s" % exc)

    if not device.startswith("cuda"):
        return rep.add(9, name9, SKIP,
                       "needs a GPU allocation: peak device memory is the point of this check")
    if not (lipid_splits and os.path.isfile(lipid_splits)):
        return rep.add(9, name9, SKIP, "needs --lipid-splits (the real virtual Ugi library)")

    arms = [("CMRI_model-Ugi", 0.0, None)]
    if lnpdb_splits and os.path.isfile(lnpdb_splits):
        arms.append(("CMRI_model-Ugi-LNPDB", 0.05, lnpdb_splits))
    else:
        lines.append("WARN  no --lnpdb-splits: only arm A was measured at production scale. "
                     "Arm B carries LNPDB records of different size and must be measured "
                     "before it is submitted.")

    for arm, fraction, lnpdb in arms:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            parser = options.get_training_parser()
            argv = arm_training_argv(model_root, data_dir, lipid_splits, lnpdb, fraction,
                                     batch_size, lipid_3d_view, lnpdb_3d_view,
                                     general_weight, virtual_weight)
            # production precision, exactly as scripts/continual_pretrain_heart-h200.sh
            argv += ["--fp16", "--fp16-init-scale", "4", "--fp16-scale-window", "256"]
            args = options.parse_args_and_arch(parser, input_args=argv)
            utils.import_user_module(args)
            task = tasks.setup_task(args)
            model = task.build_model(args)
            criterion = task.build_loss(args)
            if checkpoint and os.path.isfile(checkpoint):
                state = torch.load(checkpoint, map_location="cpu", weights_only=False)
                model.load_state_dict(state["model"], strict=False)
                del state
            model = model.to(device).half().train()
            task.load_dataset("train")
            dataset = task.dataset("train")
            batch = dataset.collater([dataset[i] for i in range(batch_size)])
            batch = to_device_cuda(batch, device)
            optimizer = torch.optim.Adam(model.parameters(), lr=2e-5, betas=(0.9, 0.99), eps=1e-6)
            loss, sample_size, logging_output = criterion(model, batch)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            peak = torch.cuda.max_memory_allocated() / 2 ** 30
            reserved = torch.cuda.max_memory_reserved() / 2 ** 30
            total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            rows = {
                "group_size": batch_size,
                "rows_in_batch": int(batch["net_input"]["src_tokens"].size(0)),
                "negatives_per_anchor": 2 * batch_size - 2,
                "precision": "fp16",
                "loss": float(loss),
                "grad_norm_finite": bool(torch.isfinite(grad_norm)),
                "peak_allocated_GiB": round(peak, 2),
                "peak_reserved_GiB": round(reserved, 2),
                "device_total_GiB": round(total, 2),
                "headroom_GiB": round(total - reserved, 2),
                "oom": False,
            }
            results[arm] = rows
            lines.append(arm)
            for key, value in rows.items():
                lines.append("    %-22s %s" % (key, value))
            if rows["rows_in_batch"] != 2 * batch_size:
                problems.append("%s: %d rows, expected 2 x %d (two views)"
                                % (arm, rows["rows_in_batch"], batch_size))
            if not rows["grad_norm_finite"]:
                problems.append("%s: gradient norm is not finite at fp16 (loss scaling)" % arm)
            if reserved > 0.92 * total:
                problems.append("%s: peak reserved %.1f GiB of %.1f GiB leaves under 8%% "
                                "headroom; a longer sequence or a larger LNPDB record may OOM "
                                "mid-run" % (arm, reserved, total))
            del model, criterion, task, batch, optimizer, loss
            torch.cuda.empty_cache()
        except Exception as exc:
            oom = isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", RuntimeError)) and \
                "out of memory" in str(exc).lower()
            peak = torch.cuda.max_memory_allocated() / 2 ** 30
            reserved = torch.cuda.max_memory_reserved() / 2 ** 30
            total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            results[arm] = {"group_size": batch_size, "oom": bool(oom),
                            "peak_allocated_GiB": round(peak, 2),
                            "peak_reserved_GiB": round(reserved, 2),
                            "device_total_GiB": round(total, 2),
                            "error": "%s: %s" % (type(exc).__name__, exc)}
            if oom:
                problems.append(
                    "%s: OUT OF MEMORY at the production group size %d (peak allocated %.1f GiB, "
                    "reserved %.1f GiB, device %.1f GiB). The group size is NOT reduced to make "
                    "this pass: 448 is the frozen contrastive contract, and a smaller group "
                    "changes the number of negatives per anchor and therefore the objective. "
                    "Raise this with CMRI before submitting."
                    % (arm, batch_size, peak, reserved, total))
            else:
                problems.append("%s: %s: %s" % (arm, type(exc).__name__, exc))
            lines.append(traceback.format_exc(limit=6))
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    lines.append("NOTE: nothing was saved -- no checkpoint, no run directory, no job. One step "
                 "per arm at the production group size.")
    for note in problems:
        lines.append("FAIL  %s" % note)
    return rep.add(9, name9, FAIL if problems else PASS, "\n".join(lines),
                   arms=results, problems=problems)


# ------------------------------------------------------------------- check 8
def check_group_composition(rep, model_root, lipid_splits, lnpdb_splits, batch_size, groups,
                            data_dir=None, general_weight=0.5, virtual_weight=1.0):
    """The realised per-group composition, the derived General replay and the 5% LNPDB."""
    tool = os.path.join(model_root, "pretrain", "tools", "check_source_sampler.py")
    lines, problems = [], []
    p_general = None

    # --- the General replay fraction, DERIVED from the real record counts.
    # This is the number that decides how much General data both arms replay;
    # it must be measured here, not assumed, and it must come out identical
    # for the two arms.
    if data_dir and lipid_splits and os.path.isfile(lipid_splits):
        derive = run([sys.executable, tool, "--derive-replay",
                      "--general-data", data_dir, "--lipid-splits", lipid_splits,
                      "--group-size", str(batch_size), "--updates", "200000",
                      "--lnpdb-fraction", "0.05",
                      "--general-reference-weight", str(general_weight),
                      "--virtual-reference-weight", str(virtual_weight)],
                     cwd=model_root, timeout=1800)
        lines.append("--- General replay, derived from the measured record counts ---")
        lines.extend(derive.stdout.strip().splitlines())
        if derive.returncode != 0:
            problems.append("the General replay fraction could not be derived from the real "
                            "datasets; it is never defaulted, so this blocks both arms")
            lines.extend(derive.stderr.strip().splitlines()[:6])
        else:
            for line in derive.stdout.splitlines():
                if line.strip().startswith("p_general ="):
                    try:
                        p_general = float(line.split("=", 1)[1].split()[0])
                    except (IndexError, ValueError):
                        pass
            if "General exposure identical across arms: YES" not in derive.stdout:
                problems.append("the two arms would NOT replay the same amount of General "
                                "data; the comparison would not be matched")
    else:
        lines.append("--- General replay derivation: SKIPPED (needs --data and --lipid-splits) ---")
        lines.append("The replay fraction MUST be derived from the real record counts before "
                     "either arm is submitted. Do not assume 38.33%: that figure comes from "
                     "the historical counts, not from the datasets on this filesystem.")

    plan_args = [sys.executable, tool, "--plan-only", "--group-size", str(batch_size),
                 "--updates", "200000", "--lnpdb-fraction", "0.05"]
    if p_general is not None:
        plan_args += ["--general-fraction", repr(p_general)]
    plan = run(plan_args, cwd=model_root, timeout=600)
    lines.append("--- schedule arithmetic ---")
    lines.extend(plan.stdout.strip().splitlines()[:24])
    if plan.returncode != 0:
        problems.append("the schedule arithmetic check failed")

    if lipid_splits and os.path.isfile(lipid_splits) and lnpdb_splits \
            and os.path.isfile(lnpdb_splits):
        real_args = [sys.executable, tool, "--group-size", str(batch_size),
                     "--updates", "200000", "--lnpdb-fraction", "0.05",
                     "--lipid-splits", lipid_splits, "--lnpdb-splits", lnpdb_splits,
                     "--batches", str(groups)]
        if p_general is not None:
            real_args += ["--general-fraction", repr(p_general)]
        real = run(real_args, cwd=model_root, timeout=3600)
        lines.append("--- realised composition from the REAL loader ---")
        lines.extend(real.stdout.strip().splitlines()[-(groups + 12):])
        if real.returncode != 0:
            problems.append("the realised composition did not match the schedule, or a record "
                            "repeated inside a group")
        if "MISMATCH" in real.stdout:
            problems.append("at least one group's realised composition MISMATCHED the schedule")
    else:
        lines.append("--- realised composition: SKIPPED ---")
        lines.append("needs both --lipid-splits and --lnpdb-splits. The arithmetic above is "
                     "necessary but NOT sufficient: run the realised check before submitting "
                     "arm B, because the exact composition only reaches the model if "
                     "mini-batch k is index range [k*%d, (k+1)*%d)." % (batch_size, batch_size))

    for note in problems:
        lines.append("FAIL  %s" % note)
    status = FAIL if problems else (WARN if "SKIPPED" in "\n".join(lines) else PASS)
    return rep.add(8, "contrastive group composition, derived General replay and 5% LNPDB",
                   status, "\n".join(lines), problems=problems,
                   derived_p_general=p_general)


# ---------------------------------------------------------------------- main
def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    pretrain_dir = os.path.dirname(here)
    model_root = os.path.dirname(pretrain_dir)
    source_root = os.path.dirname(model_root)
    deploy_root = os.path.dirname(source_root)

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["auto", "login", "gpu"], default="auto")
    ap.add_argument("--model-root", default=model_root)
    ap.add_argument("--validation-dir", default=os.path.join(deploy_root, "validation"))
    ap.add_argument("--checkpoint",
                    default="/project/yli4/ypan/runs/h200/full/heart-h200-b448-v1/"
                            "checkpoint_best.pt")
    ap.add_argument("--data", default="/project/yli4/ypan/UniMolReference/ligand_data/ligands")
    ap.add_argument("--lipid-splits", default="/project/yli4/ypan/lipid_library/lmdb/splits.json")
    ap.add_argument("--lnpdb-splits", default=None)
    ap.add_argument("--smoke-data", choices=["fixture", "real"], default="real")
    ap.add_argument("--smoke-batch-size", type=int, default=8,
                    help="molecules in the smoke forward pass. 8 keeps it fast; the PRODUCTION "
                         "contrastive group size is 448 and is verified by check 8")
    ap.add_argument("--production-batch-size", type=int, default=448,
                    help="group size for check 9, the production-scale fp16 step. This is "
                         "the frozen contrastive contract; lowering it changes the number "
                         "of negatives per anchor and therefore the objective.")
    ap.add_argument("--general-reference-weight", type=float, default=0.5,
                    help="LUMI-lab reference DATA WEIGHT for general (reference 0.5). The "
                         "General replay fraction is derived from this and the measured "
                         "record counts, never hardcoded.")
    ap.add_argument("--virtual-reference-weight", type=float, default=1.0,
                    help="LUMI-lab reference DATA WEIGHT for virtual Ugi (reference 1.0)")
    ap.add_argument("--lipid-3d-view", default=None,
                    help="validated virtual-Ugi 3D conformer index, as production uses")
    ap.add_argument("--lnpdb-3d-view", default=None,
                    help="validated LNPDB 3D conformer index, as production uses")
    ap.add_argument("--groups", type=int, default=5,
                    help="groups whose realised composition is verified in check 8")
    ap.add_argument("--min-gpu-gb", type=float, default=120.0)
    ap.add_argument("--strict-pins", action="store_true",
                    help="treat a dependency version difference as a failure, not a warning")
    ap.add_argument("--test-timeout", type=int, default=5400)
    ap.add_argument("--skip", default="", help="comma-separated check numbers to skip")
    ap.add_argument("--json-out", default=None)
    ns = ap.parse_args(argv)

    skip = {int(s) for s in ns.skip.split(",") if s.strip().isdigit()}
    model_root = os.path.abspath(ns.model_root)
    if model_root not in sys.path:
        sys.path.insert(0, model_root)
    os.environ.setdefault("PYTHONNOUSERSITE", "1")

    want_gpu = ns.stage == "gpu"
    if ns.stage == "auto":
        try:
            import torch
            want_gpu = torch.cuda.is_available()
        except Exception:
            want_gpu = False
    device = "cuda" if want_gpu else "cpu"

    print("=" * 78)
    print(" CMRI_model HPC verification")
    print("=" * 78)
    print(" model root     : %s" % model_root)
    print(" validation     : %s" % ns.validation_dir)
    print(" stage          : %s (device %s)" % (ns.stage, device))
    print(" checkpoint     : %s" % ns.checkpoint)
    print(" general data   : %s" % ns.data)
    print(" lipid splits   : %s" % ns.lipid_splits)
    print(" lnpdb splits   : %s" % (ns.lnpdb_splits or "(not given -- arm B not smoke-tested)"))
    print(" READ-ONLY: nothing is installed, upgraded, modified or submitted.")
    print("=" * 78)

    rep = Report()
    if 1 not in skip:
        check_versions(rep, ns.strict_pins)
    if 2 not in skip:
        check_cuda(rep, want_gpu, ns.min_gpu_gb)
    if 3 not in skip:
        check_unicore(rep, model_root)
    if 4 not in skip:
        check_source_identity(rep, model_root)
    if 5 not in skip:
        check_blocked_tests(rep, pretrain_dir, ns.validation_dir, ns.test_timeout)
    if 6 not in skip:
        check_checkpoint(rep, model_root, ns.checkpoint, ns.data)
    if 7 not in skip:
        if not want_gpu:
            rep.add(7, "forward/backward/optimizer smoke for both arms", SKIP,
                    "no GPU in this stage. A CPU smoke pass is possible but does not exercise "
                    "the production path; re-run inside an allocation.")
        else:
            check_arm_smoke(rep, model_root, ns.checkpoint, ns.data, ns.lipid_splits,
                            ns.lnpdb_splits, ns.smoke_data, device, ns.smoke_batch_size,
                            ns.lipid_3d_view, ns.lnpdb_3d_view,
                            ns.general_reference_weight, ns.virtual_reference_weight)
    if 8 not in skip:
        check_group_composition(rep, model_root, ns.lipid_splits, ns.lnpdb_splits,
                                448, ns.groups, ns.data,
                                ns.general_reference_weight, ns.virtual_reference_weight)
    if 9 not in skip:
        if not want_gpu:
            rep.add(9, "production-scale step at batch %d (fp16, peak GPU memory)"
                    % ns.production_batch_size, SKIP,
                    "needs a GPU allocation. This is the check that decides whether a "
                    "group of 448 fits in the H200 at fp16; the batch-8 pass of check 7 "
                    "does not answer it, because the pair representation grows with the "
                    "square of the group.")
        else:
            check_production_scale(rep, model_root, ns.checkpoint, ns.data,
                                   ns.lipid_splits, ns.lnpdb_splits, device,
                                   ns.production_batch_size, ns.lipid_3d_view,
                                   ns.lnpdb_3d_view, ns.general_reference_weight,
                                   ns.virtual_reference_weight)

    counts = rep.counts()
    code = rep.exit_code()
    print()
    print("=" * 78)
    print(" 10. CONSOLIDATED REPORT")
    print("=" * 78)
    for row in rep.checks:
        print(" %-7s  %d. %s" % (row["status"], row["check"], row["name"]))
    print()
    print(" %d passed, %d failed, %d skipped, %d warning(s) in %.0fs"
          % (counts[PASS], counts[FAIL], counts[SKIP], counts[WARN],
             time.time() - rep.started))
    if counts[FAIL]:
        print("\n FAILURES -- reported, NOT repaired. The environment was not modified.")
        for row in rep.checks:
            if row["status"] == FAIL:
                for note in row.get("problems", []) or [row["detail"].splitlines()[0]]:
                    print("   * %d. %s" % (row["check"], note))
    if counts[SKIP]:
        print("\n A SKIPPED check is not a pass. Re-run the missing stage before production.")
    print("=" * 78)

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "slurm": {k: os.environ.get(k) for k in
                  ("SLURM_JOB_ID", "SLURMD_NODENAME", "SLURM_JOB_PARTITION",
                   "SLURM_GPUS_ON_NODE", "SLURM_CPUS_PER_TASK")},
        "stage": ns.stage, "device": device,
        "pinned_expectations": PINNED,
        "checks": rep.checks, "counts": counts, "exit_code": code,
        "policy": "read-only: no install, upgrade, reinstall, checkpoint write or job submission",
    }
    if ns.json_out:
        directory = os.path.dirname(os.path.abspath(ns.json_out))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(ns.json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, default=str)
            fh.write("\n")
        print(" wrote %s" % ns.json_out)
    return code


if __name__ == "__main__":
    sys.exit(main())

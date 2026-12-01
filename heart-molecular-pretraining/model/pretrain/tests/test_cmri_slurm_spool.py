"""Slurm spool execution and the heart_v2 resource-guard contract.

Two production blockers an independent review reproduced, both fixed here and
pinned by these tests:

P0-1  sbatch does not run the file you submit. It copies the script into the
      Slurm spool directory and runs THAT, so every CMRI_model wrapper that
      resolved a sibling through "$(dirname "${BASH_SOURCE[0]}")" died with
      exit 1 inside the job -- after the allocation had been granted. The fix
      is scripts/cmri_checkout.sh plus the shared bootstrap block; these tests
      copy the real wrappers into an unrelated temporary directory, set
      SLURM_JOB_ID, mock scontrol, and require that the correct checkout is
      found.

P0-2  the engine runs `heart_v2.guard --profile continual`, which refuses a
      job carrying no HEART_V2_PROFILE. The arms submit through sbatch
      directly, so they were refused on arrival. The fix exports the profile
      contract (profile + config hash), which keeps every allocation check AND
      adds the drift check.

NOTHING here submits a Slurm job: sbatch and scontrol are mocked, and the
engine is replaced by a stub that only reports the path it was reached at.
"""
import json
import os
import shutil
import stat
import subprocess
import sys

import pytest

from conftest import find_bash

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PRETRAIN_DIR = os.path.dirname(TESTS_DIR)
MODEL_ROOT = os.path.dirname(PRETRAIN_DIR)
REPO_ROOT = os.path.dirname(MODEL_ROOT)
SCRIPTS_DIR = os.path.join(PRETRAIN_DIR, "scripts")

BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="no usable bash on this host")

# Every CMRI_model script that sbatch can spool (it carries #SBATCH headers)
# and that must therefore resolve its checkout the robust way. The engine
# each wrapper delegates to, or None for the self-contained verifier.
SPOOLABLE = {
    "continual_pretrain_cmri_model-h200.sh": "continual_pretrain_heart-h200.sh",
    "pretrain_cmri_model-h200.sh": "pretrain_heart-h200.sh",
    "pretrain_cmri_model.sh": "pretrain_heart.sh",
    "pretrain_cmri_model_smoke.sh": "pretrain_smoke.sh",
    "verify_cmri_model_hpc.sh": None,
}
# Not spoolable (no #SBATCH header) but migrated anyway: a wrapper with the
# bug is a wrapper that breaks the day someone does submit it.
ALSO_MIGRATED = {"check_cmri_model_env.sh": "check_heart_env.sh"}


def _exe(path, body):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


@pytest.fixture
def fake_checkout(tmp_path):
    """A structurally valid checkout holding the REAL wrappers and resolver,
    with stub engines. Nothing here can start training."""
    co = tmp_path / "checkout" / "heart-molecular-pretraining"
    scripts = co / "model" / "pretrain" / "scripts"
    scripts.mkdir(parents=True)
    (co / "model" / "unimol").mkdir(parents=True)
    (co / "model" / "pretrain" / "tools").mkdir(parents=True)
    (scripts / "heart_lib.sh").write_text("# stub\n", encoding="utf-8")

    for name in ("cmri_checkout.sh", "cmri_checkout_bootstrap.inc", "cmri_gpu_node.sh"):
        shutil.copy(os.path.join(SCRIPTS_DIR, name), scripts / name)
    for wrapper, engine in {**SPOOLABLE, **ALSO_MIGRATED}.items():
        shutil.copy(os.path.join(SCRIPTS_DIR, wrapper), scripts / wrapper)
        if engine:
            _exe(str(scripts / engine),
                 '#!/bin/bash\necho "ENGINE_AT=$0"\necho "ENGINE_ARGS=$*"\n')
    # the verifier execs this python tool
    _exe(str(co / "model" / "pretrain" / "tools" / "verify_cmri_model_hpc.py"),
         '#!/usr/bin/env python\nprint("TOOL_REACHED")\n')
    return co


@pytest.fixture
def spool(tmp_path):
    """An unrelated directory standing in for /var/spool/slurmd/jobNNNN."""
    d = tmp_path / "var" / "spool" / "slurmd" / "job01013079"
    d.mkdir(parents=True)
    return d


@pytest.fixture
def fake_bin(tmp_path):
    d = tmp_path / "fakebin"
    d.mkdir()
    return d


def mock_scontrol(fake_bin, submitted_path):
    """scontrol show job -> the path that was submitted, as Slurm records it
    (with trailing arguments, which the parser must strip)."""
    _exe(str(fake_bin / "scontrol"),
         '#!/bin/bash\n'
         'if [ "$1" = "show" ] && [ "$2" = "job" ]; then\n'
         '  echo "JobId=$3 JobName=cmri-model-h200-continual"\n'
         f'  echo "   Command={submitted_path} --some-arg"\n'
         '  exit 0\n'
         'fi\n'
         'exit 1\n')


def run_spooled(wrapper, fake_checkout, spool, fake_bin, *, job_id="1013079",
                with_scontrol=True, env=None, args=()):
    """Copy the wrapper into the spool dir as Slurm would, then run that copy."""
    src = fake_checkout / "model" / "pretrain" / "scripts" / wrapper
    spooled = spool / "slurm_script"
    shutil.copy(src, spooled)
    if with_scontrol:
        mock_scontrol(fake_bin, str(src).replace("\\", "/"))
    e = dict(os.environ)
    e.pop("CMRI_MODEL_REPO", None)
    e.pop("HEART_REPO", None)
    # PATH: only the mock bin plus the bash toolchain, so a real scontrol or
    # sbatch on the host cannot be reached by accident.
    bash_dir = os.path.dirname(BASH)
    e["PATH"] = os.pathsep.join([str(fake_bin), bash_dir,
                                 os.path.join(os.path.dirname(bash_dir), "usr", "bin")])
    if job_id:
        e["SLURM_JOB_ID"] = job_id
    else:
        e.pop("SLURM_JOB_ID", None)
    e["CMRI_SKIP_ENV"] = "1"          # the verifier must not touch conda
    e.update(env or {})
    return subprocess.run([BASH, str(spooled), *args], cwd=str(spool), env=e,
                          capture_output=True, text=True, timeout=120)


# --------------------------------------------------------------- P0-1 spool
@pytest.mark.parametrize("wrapper,engine",
                         [(w, e) for w, e in SPOOLABLE.items() if e])
def test_spooled_wrapper_reaches_the_engine_in_the_real_checkout(
        wrapper, engine, fake_checkout, spool, fake_bin):
    """The reported failure: run from the spool dir, the wrapper must still
    find its engine in the checkout rather than exiting 1."""
    r = run_spooled(wrapper, fake_checkout, spool, fake_bin)
    assert r.returncode == 0, f"{wrapper} failed from the spool dir:\n{r.stdout}\n{r.stderr}"
    assert "ENGINE_AT=" in r.stdout, r.stdout + r.stderr
    reached = [l for l in r.stdout.splitlines() if l.startswith("ENGINE_AT=")][0]
    reached = reached.split("=", 1)[1].replace("\\", "/")
    # Git Bash reports POSIX paths and pytest hands out Windows ones, so
    # compare the checkout-relative tail rather than the drive spelling.
    assert reached.endswith(f"heart-molecular-pretraining/model/pretrain/scripts/{engine}"), reached
    # and emphatically NOT the spool directory (which ends in slurmd/jobNNNN)
    assert "/slurmd/" not in reached, reached


def test_spooled_verifier_reaches_its_python_tool(fake_checkout, spool, fake_bin):
    r = run_spooled("verify_cmri_model_hpc.sh", fake_checkout, spool, fake_bin,
                    args=("--login",))
    assert "ERROR: missing" not in r.stderr, r.stderr
    assert "cannot find scripts/cmri_checkout.sh" not in r.stderr, r.stderr


def test_the_old_bash_source_resolution_would_have_failed(fake_checkout, spool, fake_bin):
    """Pin the defect itself: resolving a sibling from the spooled copy's own
    directory finds nothing. If this ever passes, the spool simulation has
    stopped simulating anything."""
    spooled = spool / "slurm_script"
    shutil.copy(fake_checkout / "model" / "pretrain" / "scripts"
                / "continual_pretrain_cmri_model-h200.sh", spooled)
    here_engine = spool / "continual_pretrain_heart-h200.sh"
    assert not here_engine.exists()


def test_checkout_is_found_from_the_submitted_path_not_the_spooled_copy(
        fake_checkout, spool, fake_bin):
    r = run_spooled("continual_pretrain_cmri_model-h200.sh", fake_checkout, spool, fake_bin)
    assert r.returncode == 0, r.stderr
    out = r.stdout.replace("\\", "/")
    # the engine lives under the checkout, and nothing under the spool tree
    assert "heart-molecular-pretraining/model/pretrain/scripts/" in out
    assert "/slurmd/" not in out.split("ENGINE_ARGS=")[0]


def test_explicit_repo_override_works_without_scontrol(fake_checkout, spool, fake_bin):
    """A cluster whose scontrol is unavailable to the job still has a way out."""
    r = run_spooled("continual_pretrain_cmri_model-h200.sh", fake_checkout, spool,
                    fake_bin, with_scontrol=False,
                    env={"CMRI_MODEL_REPO": str(fake_checkout).replace("\\", "/")})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ENGINE_AT=" in r.stdout


def test_unresolvable_checkout_fails_with_an_actionable_message(
        fake_checkout, spool, fake_bin):
    """No scontrol, no override: it must fail loudly and say what to set,
    rather than guessing a tree."""
    r = run_spooled("continual_pretrain_cmri_model-h200.sh", fake_checkout, spool,
                    fake_bin, with_scontrol=False)
    assert r.returncode != 0
    assert "CMRI_MODEL_REPO" in r.stderr
    assert "spooled copy" in r.stderr


def test_an_invalid_explicit_override_is_fatal_not_a_silent_fallback(
        fake_checkout, spool, fake_bin, tmp_path):
    """An operator who names a tree gets a failure, never a different tree."""
    bogus = tmp_path / "not-a-checkout"
    bogus.mkdir()
    r = run_spooled("continual_pretrain_cmri_model-h200.sh", fake_checkout, spool,
                    fake_bin, env={"CMRI_MODEL_REPO": str(bogus).replace("\\", "/")})
    assert r.returncode != 0
    assert "is not a CMRI_model checkout" in r.stderr
    assert "ENGINE_AT=" not in r.stdout


def test_a_stale_heart_repo_cannot_redirect_the_job(fake_checkout, spool, fake_bin, tmp_path):
    """A leftover HEART_REPO pointing somewhere invalid must not be used."""
    bogus = tmp_path / "stale-tree"
    (bogus / "model").mkdir(parents=True)
    r = run_spooled("continual_pretrain_cmri_model-h200.sh", fake_checkout, spool,
                    fake_bin, env={"HEART_REPO": str(bogus).replace("\\", "/")})
    assert r.returncode != 0
    assert "is not a CMRI_model checkout" in r.stderr


def test_scontrol_command_with_arguments_is_parsed_to_the_path_alone(
        fake_checkout, spool, fake_bin):
    """Slurm prints `Command=/path/script.sh arg1 arg2`; the trailing argument
    must not become part of the path. The mock always appends one."""
    r = run_spooled("pretrain_cmri_model.sh", fake_checkout, spool, fake_bin)
    assert r.returncode == 0, r.stderr
    assert "--some-arg" not in r.stdout.split("ENGINE_ARGS=")[0]


def test_direct_execution_from_the_checkout_still_works(fake_checkout, fake_bin):
    """The non-Slurm path must be unaffected."""
    scripts = fake_checkout / "model" / "pretrain" / "scripts"
    e = dict(os.environ)
    e.pop("SLURM_JOB_ID", None)
    e.pop("CMRI_MODEL_REPO", None)
    e.pop("HEART_REPO", None)
    r = subprocess.run([BASH, str(scripts / "continual_pretrain_cmri_model-h200.sh")],
                       cwd=str(scripts), env=e, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ENGINE_AT=" in r.stdout


# ------------------------------------------------- the bootstrap cannot drift
def test_every_spoolable_script_carries_the_canonical_bootstrap():
    canonical = open(os.path.join(SCRIPTS_DIR, "cmri_checkout_bootstrap.inc"),
                     encoding="utf-8").read().rstrip("\n")
    for name in list(SPOOLABLE) + list(ALSO_MIGRATED):
        text = open(os.path.join(SCRIPTS_DIR, name), encoding="utf-8").read()
        assert canonical in text, (
            f"{name} does not carry the canonical bootstrap block verbatim. "
            "Copy scripts/cmri_checkout_bootstrap.inc into it rather than "
            "hand-editing one copy.")


def test_no_cmri_script_resolves_a_sibling_from_bash_source_any_more():
    """The regression itself: a new wrapper written the old way fails here."""
    offenders = []
    for name in list(SPOOLABLE) + list(ALSO_MIGRATED):
        path = os.path.join(SCRIPTS_DIR, name)
        for i, line in enumerate(open(path, encoding="utf-8"), 1):
            s = line.strip()
            if s.startswith("#"):
                continue
            # The defect is deriving a DIRECTORY from the running file: under
            # sbatch that is the spool dir. Naming the variable in an error
            # message, or handing it to the resolver as a fallback, is fine.
            if 'dirname "${BASH_SOURCE[0]}"' in s:
                offenders.append(f"{name}:{i}: {s}")
    assert not offenders, (
        "a sibling is resolved from the spooled copy's own directory:\n"
        + "\n".join(offenders))


def test_the_resolver_reports_its_provenance(fake_checkout, spool, fake_bin):
    """--print exists so a job that mis-resolves can be diagnosed."""
    scripts = fake_checkout / "model" / "pretrain" / "scripts"
    mock_scontrol(fake_bin, str(scripts / "cmri_checkout.sh").replace("\\", "/"))
    e = dict(os.environ)
    e.pop("CMRI_MODEL_REPO", None)
    e.pop("HEART_REPO", None)
    e["PATH"] = os.pathsep.join([str(fake_bin), os.path.dirname(BASH)])
    e["SLURM_JOB_ID"] = "1013079"
    r = subprocess.run([BASH, str(scripts / "cmri_checkout.sh"), "--print"],
                       cwd=str(spool), env=e, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "CMRI_REPO_ROOT=" in r.stdout
    assert "scontrol Command=" in r.stdout


# ------------------------------------------------------------- P0-2 the guard
def _alloc_env(**over):
    """A valid `continual` allocation as Slurm would present it."""
    env = {
        "SLURM_JOB_ID": "999001",
        "SLURM_CPUS_PER_TASK": "16",
        "SLURM_MEM_PER_NODE": str(200 * 1024),
        "SLURM_JOB_PARTITION": "gpu",
        "SLURM_GPUS_ON_NODE": "1",
        "SLURMD_NODENAME": "cmri-gpu05",
        # the GPU model cannot be read without a GPU; the type check is the
        # one piece that must run on the real node
        "HEART_V2_ALLOW_UNVERIFIED_GPU_TYPE": "1",
    }
    env.update(over)
    return env


def _run_guard(extra):
    e = dict(os.environ)
    for k in ("HEART_V2_PROFILE", "HEART_V2_CONFIG_SHA", "HEART_V2_ALLOW_DIRECT"):
        e.pop(k, None)
    e.update(extra)
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, "-m", "heart_v2.guard", "--profile", "continual"],
                          cwd=PRETRAIN_DIR, env=e, capture_output=True, text=True, timeout=120)


def _config_sha():
    r = subprocess.run(
        [sys.executable, "-c",
         "from heart_v2 import config as C; cfg,_,_ = C.load(); print(C.config_hash(cfg))"],
        cwd=PRETRAIN_DIR, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_a_bare_sbatch_submission_is_refused_by_the_guard():
    """The reported P0: this is what the arms used to do."""
    r = _run_guard(_alloc_env())
    assert r.returncode == 1
    assert "not submitted by bin/heart" in r.stderr


def test_the_profile_contract_the_arms_export_satisfies_the_guard():
    r = _run_guard(_alloc_env(HEART_V2_PROFILE="continual",
                              HEART_V2_CONFIG_SHA=_config_sha()))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "allocation matches profile continual" in r.stdout


@pytest.mark.parametrize("bad,needle", [
    ({"SLURM_CPUS_PER_TASK": "250"}, "SLURM_CPUS_PER_TASK=250"),
    ({"SLURM_MEM_PER_NODE": str(64 * 1024)}, "SLURM_MEM_PER_NODE"),
    ({"SLURM_JOB_PARTITION": "cpu"}, "partition cpu"),
    ({"SLURM_GPUS_ON_NODE": "2"}, "SLURM_GPUS_ON_NODE=2"),
])
def test_every_resource_check_still_fires_under_the_contract(bad, needle):
    """Integrating with the guard must not blunt it."""
    env = _alloc_env(HEART_V2_PROFILE="continual", HEART_V2_CONFIG_SHA=_config_sha())
    env.update(bad)
    r = _run_guard(env)
    assert r.returncode == 1, r.stdout
    assert "ALLOCATION MISMATCH" in r.stderr
    assert needle in r.stderr


def test_a_missing_gpu_allocation_is_refused():
    env = _alloc_env(HEART_V2_PROFILE="continual", HEART_V2_CONFIG_SHA=_config_sha())
    env.pop("SLURM_GPUS_ON_NODE")
    r = _run_guard(env)
    assert r.returncode == 1
    assert "no GPU was allocated" in r.stderr


def test_configuration_drift_is_refused_which_allow_direct_would_have_skipped():
    """The contract buys a check the direct-submission escape does not have."""
    r = _run_guard(_alloc_env(HEART_V2_PROFILE="continual",
                              HEART_V2_CONFIG_SHA="0" * 64))
    assert r.returncode == 1
    assert "CONFIGURATION DRIFT" in r.stderr


def test_the_arm_library_exports_the_profile_contract():
    lib = open(os.path.join(SCRIPTS_DIR, "cmri_model_arm_lib.sh"), encoding="utf-8").read()
    assert "HEART_V2_PROFILE=continual" in lib
    assert "HEART_V2_CONFIG_SHA=$v2_sha" in lib
    # and it must not take the weaker escape: prose explaining why it was
    # rejected is fine, an executable line setting it is not.
    live = [l.strip() for l in lib.splitlines()
            if "HEART_V2_ALLOW_DIRECT" in l and not l.strip().startswith("#")]
    assert not live, live


def test_the_guard_is_not_disabled_anywhere_in_the_new_scripts():
    """No new script may skip, stub or override the guard."""
    offenders = []
    for name in os.listdir(SCRIPTS_DIR):
        if not name.startswith(("cmri_", "continual_virtual", "pretrain_cmri",
                                "verify_cmri", "check_cmri")):
            continue
        p = os.path.join(SCRIPTS_DIR, name)
        if not os.path.isfile(p):
            continue
        for i, line in enumerate(open(p, encoding="utf-8"), 1):
            s = line.strip()
            if s.startswith("#"):
                continue
            if "HEART_V2_ALLOW_DIRECT" in s or "SKIP_GUARD" in s or "--no-guard" in s:
                offenders.append(f"{name}:{i}: {s}")
    assert not offenders, "the resource guard is being bypassed:\n" + "\n".join(offenders)


def test_the_wrapper_header_matches_the_continual_profile():
    """The allocation the guard checks comes from this header, so a drift here
    is what the guard would reject at job start."""
    header = {}
    for line in open(os.path.join(SCRIPTS_DIR, "continual_pretrain_cmri_model-h200.sh"),
                     encoding="utf-8"):
        if not line.startswith("#SBATCH"):
            continue
        part = line.split(None, 1)[1].strip()
        if "=" in part:
            k, v = part.split("=", 1)
            header[k] = v
    r = subprocess.run(
        [sys.executable, "-c",
         "import json;from heart_v2 import config as C;cfg,_,_=C.load();"
         "print(json.dumps(C.profile(cfg,'continual')))"],
        cwd=PRETRAIN_DIR, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    prof = json.loads(r.stdout)
    assert header["--cpus-per-task"] == str(prof["cpus_per_task"])
    assert header["--mem"] == str(prof["mem"])
    assert header["--gres"] == prof["gres"]
    assert header["--partition"] == prof["partition"]
    assert header["--time"] == prof["time"]

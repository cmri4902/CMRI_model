"""CMRI_model: the two arm entry points, the CMRI_model-named wrappers, and the
backward compatibility of the engine launcher.

LOCAL tests. They run the arm scripts in CHECK mode against tiny fixture files
in a temp directory; nothing is submitted, no GPU is used, and no HPC path is
touched. `bash` must be available (it is on CMRI and in Git Bash on Windows).

What is asserted
----------------
* every shell script in scripts/ passes `bash -n`;
* the engine launcher's DEFAULTS are byte-for-byte the historical behaviour:
  run subdirectory `continual`, task `unimol_contrastive_continual`,
  `--valid-subset valid`, and the historical --general-data-weight /
  --lipid-data-weight flags are still passed for that task;
* HEART_SOURCE_ARGS is refused for the default task, so a per-group source
  fraction can never be confused with a LUMI per-epoch data weight;
* HEART_RUN_SUBDIR cannot escape the output root;
* each CMRI_model-named wrapper execs its historical engine and carries an
  identical #SBATCH resource block (only the job name differs);
* arm A refuses LNPDB input; arm B requires it and refuses to start without it;
* both arms default to check-only and need TWO confirmations to submit;
* the two arms' matched-configuration fingerprints differ ONLY in the expected
  lines;
* the printed submission command is paste-safe and contains the right task,
  output root, run name and source fractions.
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PRETRAIN_DIR = os.path.dirname(HERE)
MODEL_ROOT = os.path.dirname(PRETRAIN_DIR)
REPO_ROOT = os.path.dirname(MODEL_ROOT)
SCRIPTS = os.path.join(PRETRAIN_DIR, "scripts")

BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="bash is not available on this host")

ARM_A = os.path.join(SCRIPTS, "continual_virtual_only.sh")
ARM_B = os.path.join(SCRIPTS, "continual_virtual_lnpdb.sh")
ENGINE = os.path.join(SCRIPTS, "continual_pretrain_heart-h200.sh")
FRONT_DOOR = os.path.join(SCRIPTS, "continual_pretrain_cmri_model-h200.sh")

WRAPPERS = {
    "pretrain_cmri_model-h200.sh": "pretrain_heart-h200.sh",
    "pretrain_cmri_model.sh": "pretrain_heart.sh",
    "pretrain_cmri_model_smoke.sh": "pretrain_smoke.sh",
    "check_cmri_model_env.sh": "check_heart_env.sh",
    "continual_pretrain_cmri_model-h200.sh": "continual_pretrain_heart-h200.sh",
}


# The historical record counts from the final configuration document. They are
# the INPUT to the derivation, never a hardcoded fraction: production measures
# the real LMDBs and may get a different answer.
HISTORICAL_GENERAL_RECORDS = 18837320
HISTORICAL_VIRTUAL_RECORDS = 15152801
EXPECTED_P_GENERAL = 0.38331705225016943      # floor(0.5*N_g)/(floor(0.5*N_g)+N_v)


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def sbatch_block(text):
    return [line for line in text.splitlines() if line.startswith("#SBATCH")]


@pytest.fixture
def fixtures(tmp_path):
    """Minimal stand-ins for the checkpoint and the two splits.json files."""
    ckpt = tmp_path / "checkpoint_best.pt"
    ckpt.write_bytes(b"synthetic checkpoint")
    ugi = tmp_path / "ugi"
    ugi.mkdir()
    (ugi / "splits.json").write_text(
        '{"complete": true, "train": ["s0/train.lmdb"], "valid": ["s0/valid.lmdb"]}',
        encoding="utf-8")
    lnpdb = tmp_path / "lnpdb"
    lnpdb.mkdir()
    (lnpdb / "splits.json").write_text(
        '{"complete": true, "train": ["s0/train.lmdb"], "valid": ["s0/valid.lmdb"]}',
        encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    return {"ckpt": str(ckpt), "ugi": str(ugi / "splits.json"),
            "lnpdb": str(lnpdb / "splits.json"), "out": str(out)}


def run_arm(script, fixtures, *args, lnpdb=False, extra_env=None):
    env = dict(os.environ)
    env.update({
        "CMRI_PYTHON": sys.executable,
        "CMRI_GENERAL_CHECKPOINT": fixtures["ckpt"],
        "CMRI_UGI_SPLITS": fixtures["ugi"],
        "CMRI_OUTPUT_ROOT": fixtures["out"],
        # The General replay fraction is DERIVED from measured LMDB record
        # counts, and these fixtures have no real LMDBs. Supply the counts
        # explicitly -- the documented preflight/testing override, which the
        # launcher marks in the fingerprint as NOT measured. Using the
        # historical counts here keeps the expected fraction at ~38.33%.
        "CMRI_GENERAL_RECORDS": str(HISTORICAL_GENERAL_RECORDS),
        "CMRI_VIRTUAL_RECORDS": str(HISTORICAL_VIRTUAL_RECORDS),
    })
    if lnpdb:
        env["CMRI_LNPDB_SPLITS"] = fixtures["lnpdb"]
    env.update(extra_env or {})
    return subprocess.run([BASH, script, *args], capture_output=True, text=True, env=env,
                          cwd=SCRIPTS, timeout=300)


# ------------------------------------------------------------------- syntax
def test_every_shell_script_parses():
    checked = 0
    for dirpath, dirnames, filenames in os.walk(SCRIPTS):
        for name in sorted(filenames):
            if not (name.endswith(".sh") or name.endswith(".sbatch")):
                continue
            path = os.path.join(dirpath, name)
            proc = subprocess.run([BASH, "-n", path], capture_output=True, text=True)
            assert proc.returncode == 0, "%s: %s" % (name, proc.stderr)
            checked += 1
    assert checked >= 20, "expected to syntax-check the whole scripts tree, saw %d" % checked


# --------------------------------------------------- engine backward compatibility
def test_engine_defaults_are_the_historical_behaviour():
    text = read(ENGINE)
    assert 'continual_task="${HEART_CONTINUAL_TASK:-unimol_contrastive_continual}"' in text
    assert 'run_subdir="${HEART_RUN_SUBDIR:-continual}"' in text
    assert 'valid_subset="${HEART_VALID_SUBSET:-valid}"' in text
    assert 'save_dir="$OUTPUT_ROOT/$run_subdir/$run_name"' in text
    # the historical data-weight flags are still passed, for the default task only
    assert 'if [ "$continual_task" = "unimol_contrastive_continual" ]; then' in text
    assert '--general-data-weight "$general_data_weight" --lipid-data-weight "$lipid_data_weight"' \
        in text
    assert '--require-equal-coordinate-slots' in text
    # and the historical run name default is untouched
    assert 'run_name="${RUN_NAME:-heart-lipid-continual-v1}"' in text


def test_engine_refuses_source_args_for_the_default_task():
    text = read(ENGINE)
    assert "HEART_SOURCE_ARGS is only for an alternative HEART_CONTINUAL_TASK" in text


def test_engine_refuses_a_run_subdir_that_escapes_the_output_root():
    text = read(ENGINE)
    assert "HEART_RUN_SUBDIR must be a single directory name" in text
    assert "''|*/*|.|..)" in text


def test_engine_accepts_only_the_two_production_output_roots():
    text = read(ENGINE)
    assert "/project/yli4/ypan/runs/h200|/project/yli4/ypan/runs/h200/CMRI_model)" in text
    assert "*/runs/h200/full/*) die" in text          # the general run tree stays refused


def test_engine_passes_the_task_to_every_checkpoint_tool():
    text = read(ENGINE)
    assert text.count('--task "$continual_task"') >= 2       # init_continual_checkpoint x2
    assert '--expect-task "$continual_task"' in text
    assert '--task "$continual_task")' in text                # the registry preflight


# ---------------------------------------------------------------- wrappers
@pytest.mark.parametrize("wrapper, engine", sorted(WRAPPERS.items()))
def test_wrapper_execs_its_historical_engine(wrapper, engine):
    path = os.path.join(SCRIPTS, wrapper)
    assert os.path.isfile(path), wrapper
    text = read(path)
    # Resolved through the shared checkout resolver, not "$here/": under sbatch
    # "$here" is the Slurm spool directory and the engine is not in it. See
    # scripts/cmri_checkout.sh and tests/test_cmri_slurm_spool.py.
    assert 'engine="$(cmri_sibling %s)" || exit 1' % engine in text
    assert '"$here/%s"' % engine not in text, (
        "%s resolves its engine relative to the running file again; that breaks "
        "under sbatch, which runs a spooled copy" % wrapper)
    assert 'exec bash "$engine" "$@"' in text
    assert os.path.isfile(os.path.join(SCRIPTS, engine)), engine


@pytest.mark.parametrize("wrapper, engine", sorted(
    (w, e) for w, e in WRAPPERS.items() if w != "check_cmri_model_env.sh"))
def test_wrapper_sbatch_block_matches_its_engine_except_the_job_name(wrapper, engine):
    """A wrapper submitted with sbatch must request exactly the same resources."""
    w = sbatch_block(read(os.path.join(SCRIPTS, wrapper)))
    e = sbatch_block(read(os.path.join(SCRIPTS, engine)))
    strip = lambda lines: sorted(l for l in lines if not l.startswith("#SBATCH --job-name="))
    assert strip(w) == strip(e), "%s and %s request different resources" % (wrapper, engine)
    w_name = [l for l in w if l.startswith("#SBATCH --job-name=")]
    assert len(w_name) == 1
    assert w_name[0].split("=", 1)[1].startswith("cmri-model")


def test_the_protected_general_launchers_keep_their_historical_job_names():
    for name, job in (("pretrain_heart-h200.sh", "heart-h200-full"),
                      ("pretrain_heart.sh", "heart-pretrain-full"),
                      ("pretrain_smoke.sh", "heart-smoke-test")):
        text = read(os.path.join(SCRIPTS, name))
        assert "#SBATCH --job-name=%s" % job in text, name


# ------------------------------------------------------------------- arm A
def test_arm_a_check_mode_submits_nothing(fixtures):
    proc = run_arm(ARM_A, fixtures)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "ARM A : CMRI_model-Ugi" in out
    assert "CHECK ONLY" in out and "NOTHING WAS SUBMITTED" in out
    # Arm A is 100% of the LIPID stream but NOT 100% of all presentations:
    # General replay takes p_general (~38.33%) in BOTH arms.
    assert "LNPDB 0.00%" in out
    assert "general 38.33%" in out and "virtual Ugi 61.67%" in out
    assert "general replay       38.3317% of ALL presentations" in out
    assert "894 negatives per anchor" in out


def test_arm_a_refuses_lnpdb_input(fixtures):
    proc = run_arm(ARM_A, fixtures, lnpdb=True)
    assert proc.returncode != 0
    assert "virtual-library-only arm" in proc.stderr
    assert "cannot leak into it" in proc.stderr


def test_arm_a_run_name_and_task(fixtures):
    out = run_arm(ARM_A, fixtures).stdout
    assert "RUN_NAME='CMRI_model-continual-ugi'" in out
    assert "HEART_CONTINUAL_TASK='unimol_contrastive_lipid_sources'" in out
    assert "--lnpdb-presentation-fraction 0.0" in out
    # General replay is DERIVED by the task from the reference weights and the
    # record counts, not handed to it as a number: the value that trains cannot
    # drift from the value the fingerprint records.
    assert "--general-replay-mode reference-weights" in out
    assert "--general-reference-weight 0.5" in out
    assert "--virtual-reference-weight 1.0" in out
    assert "--general-presentation-fraction" not in out
    assert "HEART_VALID_SUBSET='valid,valid_general'" in out


# ------------------------------------------------------------------- arm B
def test_arm_b_requires_lnpdb_splits(fixtures):
    proc = run_arm(ARM_B, fixtures)                         # no CMRI_LNPDB_SPLITS
    assert proc.returncode != 0
    assert "needs CMRI_LNPDB_SPLITS" in proc.stderr
    assert "NEVER adjusted automatically" in proc.stderr


def test_arm_b_plan_is_the_five_percent_design(fixtures):
    proc = run_arm(ARM_B, fixtures, lnpdb=True)
    out = proc.stdout
    assert "ARM B : CMRI_model-Ugi-LNPDB" in out
    # 5% LNPDB is 5% of ALL presentations and is taken from the VIRTUAL share,
    # so General replay is identical to arm A's.
    assert "LNPDB 5.00%" in out
    assert "general 38.33%" in out and "virtual Ugi 56.67%" in out
    assert "4480000" in out                                  # LNPDB presentations
    assert "~22.4 per group of 448" in out
    assert "22, 23" in out                                   # the integer schedule
    assert "5.000000% (requested  5.000000%)" in out
    assert "LNPDB REPLACES virtual Ugi presentations" in out
    # arm B stops at the LNPDB readiness gate before the command is printed, so
    # the subsets are checked in the fingerprint, which is printed first.
    assert "valid_subsets              valid,valid_general,valid_lnpdb" in out


def test_arm_b_stops_at_the_lnpdb_readiness_gate(fixtures):
    """The fixture splits.json has no manifest/quality/ready receipts."""
    proc = run_arm(ARM_B, fixtures, lnpdb=True)
    assert proc.returncode != 0
    assert "LNPDB readiness check failed" in proc.stderr + proc.stdout
    assert "do NOT lower the 5% fraction" in proc.stderr
    assert "NOT READY" in proc.stdout


def test_a_non_default_fraction_is_warned_and_renamed(fixtures):
    proc = run_arm(ARM_B, fixtures, lnpdb=True,
                   extra_env={"CMRI_LNPDB_FRACTION": "0.10"})
    assert "differs from the agreed production default 0.05" in proc.stderr
    assert "CMRI_model-continual-ugi-lnpdb-f0.10" in proc.stdout


# -------------------------------------------------------------- submission gate
def test_submit_needs_two_confirmations(fixtures):
    proc = run_arm(ARM_A, fixtures, "--submit")
    assert proc.returncode != 0
    assert "also requires CMRI_CONFIRM_SUBMIT=1" in proc.stderr


def test_submit_without_sbatch_does_not_pretend_to_submit(fixtures):
    if shutil.which("sbatch"):
        pytest.skip("sbatch exists on this host; refusing to run a submission test")
    proc = run_arm(ARM_A, fixtures, "--submit", extra_env={"CMRI_CONFIRM_SUBMIT": "1"})
    assert proc.returncode != 0
    assert "sbatch not found" in proc.stderr


def test_help_lists_the_environment_contract(fixtures):
    proc = run_arm(ARM_A, fixtures, "--help")
    assert proc.returncode == 0
    for var in ("CMRI_GENERAL_CHECKPOINT", "CMRI_UGI_SPLITS", "CMRI_LNPDB_SPLITS",
                "CMRI_OUTPUT_ROOT", "CMRI_MAX_STEPS"):
        assert var in proc.stdout


def test_an_unknown_argument_is_refused(fixtures):
    proc = run_arm(ARM_A, fixtures, "--go")
    assert proc.returncode != 0
    assert "unknown argument" in proc.stderr


# ----------------------------------------------------- matched configuration
def test_the_two_fingerprints_differ_only_where_expected(fixtures):
    a = run_arm(ARM_A, fixtures).stdout
    b = run_arm(ARM_B, fixtures, lnpdb=True).stdout

    def fingerprint(text):
        rows = {}
        started = False
        for line in text.splitlines():
            if line.startswith("--- matched configuration fingerprint"):
                started = True
                continue
            if started:
                if line.startswith("--- pre-flight"):
                    break
                parts = line.split(None, 1)
                if len(parts) == 2:
                    rows[parts[0]] = parts[1].strip()
        return rows

    fa, fb = fingerprint(a), fingerprint(b)
    assert fa and fb
    differing = {k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
    expected = {"arm", "model_display_name", "run_name", "lnpdb_fraction", "lnpdb_splits",
                "lnpdb_splits_sha256", "virtual_ugi_fraction", "save_dir", "valid_subsets"}
    assert differing <= expected, "unexpected difference between the arms: %s" % (
        differing - expected)
    # and the things that MUST match really do
    for key in ("task", "loss", "arch", "general_checkpoint", "general_checkpoint_sha256",
                "general_replay_fraction", "max_steps", "batch_size_group_size", "update_freq",
                "n_gpu", "lr", "warmup_updates", "weight_decay", "seed",
                "contrastive_loss_weight", "masked_token_loss", "masked_coord_loss",
                "masked_dist_loss", "contrastive_view_mode", "save_interval_updates",
                "validate_interval_updates", "ugi_splits", "ugi_splits_sha256"):
        assert fa[key] == fb[key], key


def test_both_arms_initialise_from_the_same_checkpoint(fixtures):
    a = run_arm(ARM_A, fixtures).stdout
    b = run_arm(ARM_B, fixtures, lnpdb=True).stdout
    sha = re.compile(r"general_checkpoint_sha256\s+([0-9a-f]{64})")
    assert sha.search(a).group(1) == sha.search(b).group(1)


def test_both_arms_write_under_the_isolated_cmri_model_root(fixtures):
    for script, run_name, lnpdb in ((ARM_A, "CMRI_model-continual-ugi", False),
                                    (ARM_B, "CMRI_model-continual-ugi-lnpdb", True)):
        out = run_arm(script, fixtures, lnpdb=lnpdb).stdout
        assert "/arms/%s" % run_name in out
        assert "save_dir" in out and "/arms/%s" % run_name in out
        for forbidden in ("/runs/h200/full/", "/runs/h200/continual/", "heart_pilot_runs"):
            assert forbidden not in out
    # the run subdirectory reaches the engine as HEART_RUN_SUBDIR (arm A gets as
    # far as printing the command)
    assert "HEART_RUN_SUBDIR='arms'" in run_arm(ARM_A, fixtures).stdout


def test_smoke_mode_renames_the_run(fixtures):
    out = run_arm(ARM_A, fixtures, "--smoke", "200").stdout
    assert "CMRI_model-continual-ugi-smoke" in out
    assert "HEART_CONTINUAL_SMOKE_UPDATES='200'" in out


def test_smoke_requires_a_positive_integer(fixtures):
    proc = run_arm(ARM_A, fixtures, "--smoke", "0")
    assert proc.returncode != 0
    assert "positive integer" in proc.stderr


def test_a_larger_batch_size_warns_about_the_negative_pool(fixtures):
    proc = run_arm(ARM_A, fixtures, extra_env={"CMRI_BATCH_SIZE": "224"})
    assert "contrastive negative pool changes" in proc.stderr
    assert "446 negatives per anchor" in proc.stderr
    assert "Both arms MUST use the same value" in proc.stderr


def test_update_freq_above_one_warns_that_it_does_not_recreate_negatives(fixtures):
    proc = run_arm(ARM_A, fixtures, extra_env={"CMRI_UPDATE_FREQ": "2"})
    assert "NOT the contrastive negative pool" in proc.stderr


def test_printed_command_is_paste_safe(fixtures):
    out = run_arm(ARM_A, fixtures).stdout
    # single-quoted assignments, no backslash-escaped commas
    assert "HEART_VALID_SUBSET='valid,valid_general'" in out
    assert "valid\\,valid_general" not in out
    assert "HEART_DRY_RUN=1 bash" in out
    assert "sbatch '--export=ALL' '--job-name=CMRI_model-continual-ugi'" in out


# --------------------------------------------------------- GPU node selection
def _sbatch_line(out):
    return next(l for l in out.splitlines() if l.startswith("sbatch "))


def test_node_selection_defaults_to_cmri_gpu05(fixtures):
    """The H200 CUDA diagnostic passed on cmri-gpu05 and failed on cmri-gpu04."""
    out = run_arm(ARM_A, fixtures).stdout
    assert "gpu_node_default           cmri-gpu05" in out
    assert "'--nodelist=cmri-gpu05'" in _sbatch_line(out)
    assert "--exclude" not in _sbatch_line(out)


def test_both_arms_resolve_to_the_same_default_node(fixtures):
    """Node choice must not become an uncontrolled difference between the arms."""
    a = run_arm(ARM_A, fixtures).stdout
    b = run_arm(ARM_B, fixtures, lnpdb=True).stdout
    def node_lines(out):
        return [l for l in out.splitlines() if l.startswith(("gpu_node_default", "gpu_node_resolved"))]
    assert node_lines(a) == node_lines(b) != []


def test_an_explicit_nodelist_overrides_the_default(fixtures):
    out = run_arm(ARM_A, fixtures, extra_env={"CMRI_GPU_NODELIST": "cmri-gpu07"}).stdout
    assert "gpu_nodelist               cmri-gpu07" in out
    assert "explicit override" in out
    sbatch = _sbatch_line(out)
    assert "'--nodelist=cmri-gpu07'" in sbatch
    assert "cmri-gpu05" not in sbatch          # the default must not also be sent


def test_an_explicit_exclude_overrides_the_default_and_does_not_also_pin(fixtures):
    """Exclude must suppress the default pin: Slurm would accept both and hang."""
    out = run_arm(ARM_A, fixtures, extra_env={"CMRI_GPU_EXCLUDE": "cmri-gpu04"}).stdout
    assert "gpu_exclude                cmri-gpu04" in out
    sbatch = _sbatch_line(out)
    assert "'--exclude=cmri-gpu04'" in sbatch
    assert "--nodelist" not in sbatch


def test_the_default_can_be_handed_back_to_the_scheduler(fixtures):
    for value in ("auto", "any", "scheduler", "none", "AUTO"):
        out = run_arm(ARM_A, fixtures, extra_env={"CMRI_GPU_NODELIST": value}).stdout
        sbatch = _sbatch_line(out)
        assert "--nodelist" not in sbatch and "--exclude" not in sbatch, value
        assert "scheduler chooses" in out, value


def test_the_default_can_be_disabled(fixtures):
    out = run_arm(ARM_A, fixtures, extra_env={"CMRI_GPU_DEFAULT_NODE": ""}).stdout
    sbatch = _sbatch_line(out)
    assert "--nodelist" not in sbatch and "--exclude" not in sbatch


def test_pinning_and_excluding_at_once_is_refused(fixtures):
    proc = run_arm(ARM_A, fixtures, extra_env={"CMRI_GPU_NODELIST": "cmri-gpu05",
                                               "CMRI_GPU_EXCLUDE": "cmri-gpu04"})
    assert proc.returncode != 0
    assert "not both" in proc.stderr


def test_no_sbatch_command_ever_carries_both_node_constraints(fixtures):
    """The property that matters: never two contradictory constraints at once."""
    cases = [{}, {"CMRI_GPU_NODELIST": "cmri-gpu07"}, {"CMRI_GPU_EXCLUDE": "cmri-gpu04"},
             {"CMRI_GPU_NODELIST": "auto"}, {"CMRI_GPU_DEFAULT_NODE": ""},
             {"CMRI_GPU_DEFAULT_NODE": "cmri-gpu09"}]
    for env in cases:
        sbatch = _sbatch_line(run_arm(ARM_A, fixtures, extra_env=env).stdout)
        assert not ("--nodelist" in sbatch and "--exclude" in sbatch), (env, sbatch)


def test_the_printed_command_is_the_one_that_would_be_submitted(fixtures):
    """The printed sbatch line is rendered from the real command array."""
    out = run_arm(ARM_A, fixtures, extra_env={"CMRI_GPU_NODELIST": "cmri-gpu05"}).stdout
    sbatch = _sbatch_line(out)
    for fragment in ("'--export=ALL'", "'--job-name=CMRI_model-continual-ugi'",
                     "'--nodelist=cmri-gpu05'", "continual_pretrain_cmri_model-h200.sh"):
        assert fragment in sbatch, fragment


def test_the_shared_resolver_is_the_only_place_a_default_node_is_written():
    """New GPU jobs must not hard-code a #SBATCH --nodelist of their own."""
    resolver = os.path.join(SCRIPTS, "cmri_gpu_node.sh")
    assert os.path.isfile(resolver)
    assert 'CMRI_GPU_DEFAULT_NODE="${CMRI_GPU_DEFAULT_NODE-cmri-gpu05}"' in read(resolver)
    # Files allowed to carry a static #SBATCH --nodelist, with the reason.
    allowed = {
        # library stage: its node is config-driven (config/heart_v2.yaml), and
        # the header must match that profile or test_v2_slurm_config fails.
        "lipid_library/04_conformers_pool.sh",
    }
    offenders = []
    for root, _dirs, files in os.walk(SCRIPTS):
        for name in files:
            if not name.endswith((".sh", ".sbatch")):
                continue
            path = os.path.join(root, name)
            rel = os.path.relpath(path, SCRIPTS).replace("\\", "/")
            if rel in allowed:
                continue
            for line in read(path).splitlines():
                if line.startswith("#SBATCH") and "--nodelist" in line:
                    offenders.append((rel, line.strip()))
    assert offenders == [], offenders


# ------------------------------------------------------- HPC verification
def test_the_hpc_verification_driver_exists_and_parses():
    path = os.path.join(SCRIPTS, "verify_cmri_model_hpc.sh")
    assert os.path.isfile(path)
    text = read(path)
    assert "CMRI_GPU_NODELIST" in text and "CMRI_GPU_EXCLUDE" in text
    assert "cmri-gpu05" in text and "cmri-gpu04" in text      # the known-node history
    assert "never installs" in text or "READ-ONLY" in text
    assert "#SBATCH --job-name=cmri-model-verify" in text
    # Node selection comes from the shared resolver, never a static header pin.
    assert "cmri_gpu_node.sh" in text
    assert not any("--nodelist" in l for l in sbatch_block(text))


def test_the_verification_driver_resolves_the_default_node_without_submitting():
    """--print-submit shows the real sbatch command and submits nothing."""
    script = os.path.join(SCRIPTS, "verify_cmri_model_hpc.sh")
    env = dict(os.environ, CMRI_SKIP_ENV="1", CMRI_PYTHON=sys.executable)
    for extra, want, unwanted in (
            ({}, "--nodelist=cmri-gpu05", "--exclude"),
            ({"CMRI_GPU_NODELIST": "cmri-gpu07"}, "--nodelist=cmri-gpu07", "cmri-gpu05"),
            ({"CMRI_GPU_EXCLUDE": "cmri-gpu04"}, "--exclude=cmri-gpu04", "--nodelist"),
            ({"CMRI_GPU_NODELIST": "auto"}, "sbatch", "--nodelist"),
    ):
        proc = subprocess.run([BASH, script, "--print-submit"], capture_output=True, text=True,
                              env={**env, **extra}, cwd=SCRIPTS, timeout=300)
        assert proc.returncode == 0, proc.stderr
        line = next(l for l in proc.stdout.splitlines() if l.startswith("command:"))
        assert want in line, (extra, line)
        assert unwanted not in line, (extra, line)
        assert "nothing was submitted" in proc.stdout


def test_the_verification_driver_refuses_an_unsatisfiable_node_request():
    """Pinning and excluding the same node would leave the job pending forever."""
    script = os.path.join(SCRIPTS, "verify_cmri_model_hpc.sh")
    proc = subprocess.run([BASH, script, "--print-submit"], capture_output=True, text=True,
                          env=dict(os.environ, CMRI_SKIP_ENV="1",
                                   CMRI_GPU_NODELIST="cmri-gpu05",
                                   CMRI_GPU_EXCLUDE="cmri-gpu04"),
                          cwd=SCRIPTS, timeout=300)
    assert proc.returncode != 0
    assert "not both" in proc.stderr
    tool = os.path.join(PRETRAIN_DIR, "tools", "verify_cmri_model_hpc.py")
    assert os.path.isfile(tool)
    proc = subprocess.run([sys.executable, tool, "--help"], capture_output=True, text=True)
    assert proc.returncode == 0
    for flag in ("--stage", "--lnpdb-splits", "--strict-pins", "--smoke-data", "--json-out"):
        assert flag in proc.stdout, flag


def test_the_verification_tool_pins_the_established_environment():
    sys.path.insert(0, os.path.join(PRETRAIN_DIR, "tools"))
    import verify_cmri_model_hpc as V

    assert V.PINNED["torch"] == "2.2.2+cu121"
    assert V.PINNED["torch_cuda_build"] == "12.1"
    assert V.PINNED["numpy"] == "1.26.4"
    assert V.PINNED["rdkit"] == "2024.09.6"
    assert V.PINNED["unicore"] == "0.0.1"
    assert V.PINNED["unicore_commit"] == "ace6fae1c8479a9751f2bb1e1d6e4047427bc134"
    assert V.EXPECTED_ENV.endswith("heart_gpu")
    assert "unimol_contrastive_lipid_sources" in V.REQUIRED_TASKS
    assert "unimol_contrastive_pilot" in V.REQUIRED_TASKS


def test_the_verification_tool_reports_rather_than_repairs():
    """A version difference is a warning by default, never an install."""
    sys.path.insert(0, os.path.join(PRETRAIN_DIR, "tools"))
    import verify_cmri_model_hpc as V

    # It may MENTION an installer as diagnostic advice ("check for a pip
    # install -e of an older tree"); what it must never do is CALL one. Check
    # the parsed code, not the prose.
    import ast

    path = os.path.join(PRETRAIN_DIR, "tools", "verify_cmri_model_hpc.py")
    source = read(path)
    tree = ast.parse(source)
    installer_words = {"pip", "pip3", "conda", "install", "--upgrade", "ensurepip",
                       "easy_install"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = ast.dump(node.func)
        assert "os.system" not in name.replace("'", ""), "the tool must not call os.system"
        literals = {n.value for n in ast.walk(node)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        overlap = literals & installer_words
        assert not overlap, (
            "a call in the verification tool references an installer: %s" % sorted(overlap))
    assert "never installs" in source

    rep = V.Report()
    rep.add(1, "x", V.FAIL, "d")
    rep.add(2, "y", V.PASS, "d")
    assert rep.exit_code() == 1
    rep2 = V.Report()
    rep2.add(1, "x", V.SKIP, "d")
    assert rep2.exit_code() == 2          # nothing could be checked
    rep3 = V.Report()
    rep3.add(1, "x", V.PASS, "d")
    assert rep3.exit_code() == 0

# ------------------------------------------- final composition (General replay)
def test_both_arms_derive_the_same_general_replay_fraction(fixtures):
    """The shared baseline. If the arms replayed different amounts of General
    data, the LNPDB comparison would be measuring two things at once."""
    a = run_arm(ARM_A, fixtures).stdout
    b = run_arm(ARM_B, fixtures, lnpdb=True).stdout
    for out in (a, b):
        assert "general_replay_fraction    0.383317052250" in out, out[:400]
    fa = [l for l in a.splitlines() if l.startswith("general_replay_fraction")][0]
    fb = [l for l in b.splitlines() if l.startswith("general_replay_fraction")][0]
    assert fa == fb


def test_the_replay_fraction_is_derived_not_hardcoded(fixtures):
    """No literal percentage anywhere in the launchers: the number comes from
    the record counts, so a different library gives a different fraction."""
    for name in ("cmri_model_arm_lib.sh", "continual_virtual_only.sh",
                 "continual_virtual_lnpdb.sh"):
        src = read(os.path.join(SCRIPTS, name))
        for line in src.splitlines():
            s = line.strip()
            if s.startswith("#"):
                continue
            assert "0.383317" not in s, "%s hardcodes the derived fraction: %s" % (name, s)
            assert "0.3833" not in s, "%s hardcodes the derived fraction: %s" % (name, s)
            assert "38.33" not in s, "%s hardcodes the derived fraction: %s" % (name, s)


def test_a_different_library_size_changes_the_fraction(fixtures):
    """Proves the derivation is live: halve the virtual library and the replay
    share rises."""
    out = run_arm(ARM_A, fixtures, extra_env={
        "CMRI_VIRTUAL_RECORDS": str(HISTORICAL_VIRTUAL_RECORDS // 2)}).stdout
    line = [l for l in out.splitlines() if l.startswith("general_replay_fraction")][0]
    value = float(line.split()[1])
    assert value > EXPECTED_P_GENERAL + 0.1, line


def test_the_fingerprint_records_the_counts_and_their_provenance(fixtures):
    """A reviewer must be able to see WHICH counts produced the fraction, and
    whether they were measured or supplied."""
    out = run_arm(ARM_A, fixtures).stdout
    assert "general_records_counted    %d" % HISTORICAL_GENERAL_RECORDS in out
    assert "virtual_records_counted    %d" % HISTORICAL_VIRTUAL_RECORDS in out
    assert "general_selected_records   9418660" in out
    assert "general_reference_weight   0.5" in out
    assert "virtual_reference_weight   1.0" in out
    # and an override must be labelled as not measured
    assert "EXPECTED OVERRIDE" not in out
    assert "NOT measured" in out


def test_half_specified_record_counts_are_refused(fixtures):
    """Mixing one measured count with one assumed count would silently
    corrupt the derivation."""
    env = {"CMRI_VIRTUAL_RECORDS": ""}
    proc = run_arm(ARM_A, fixtures, extra_env=env)
    assert proc.returncode != 0
    assert "BOTH CMRI_GENERAL_RECORDS and CMRI_VIRTUAL_RECORDS" in proc.stderr


def test_unmeasurable_counts_refuse_rather_than_default(fixtures, tmp_path):
    """With no counts and no real LMDBs the arm must stop, not assume 38.33%."""
    env = {"CMRI_GENERAL_RECORDS": "", "CMRI_VIRTUAL_RECORDS": "",
           "CMRI_DATA_PATH": str(tmp_path / "nonexistent")}
    proc = run_arm(ARM_A, fixtures, extra_env=env)
    assert proc.returncode != 0
    assert "never defaulted" in proc.stderr
    assert "0.3833" not in proc.stdout


def test_general_replay_is_not_described_as_none_anywhere(fixtures):
    """The superseded claim. Both arms retain General replay."""
    for script, lnpdb in ((ARM_A, False), (ARM_B, True)):
        out = run_arm(script, fixtures, lnpdb=lnpdb).stdout
        assert "general replay       NONE" not in out
        assert "NO general replay" not in out
        assert "general replay" in out.lower()


def test_the_arms_differ_only_in_the_lipid_stream(fixtures):
    """LNPDB replaces VIRTUAL presentations, never General ones."""
    a = run_arm(ARM_A, fixtures).stdout
    b = run_arm(ARM_B, fixtures, lnpdb=True).stdout

    def field(out, key):
        return [l for l in out.splitlines() if l.startswith(key)][0].split(None, 1)[1].strip()

    assert field(a, "general_replay_fraction") == field(b, "general_replay_fraction")
    va, vb = float(field(a, "virtual_ugi_fraction")), float(field(b, "virtual_ugi_fraction"))
    la, lb = float(field(a, "lnpdb_fraction")), float(field(b, "lnpdb_fraction"))
    assert la == 0.0 and lb == 0.05
    assert abs((va - vb) - 0.05) < 1e-9, (va, vb)

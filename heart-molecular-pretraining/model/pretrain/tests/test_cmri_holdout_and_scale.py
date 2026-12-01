"""The scientific safeguards an independent review asked for.

P1-3  the reserved experimental identities must be excluded from BOTH arms'
      continual training data, and when the list is unavailable that must be
      reported as UNRESOLVED rather than quietly passing.

P1-2  the verifier must measure the PRODUCTION group size (448) in the
      production precision and report peak GPU memory, while keeping the cheap
      batch-8 diagnostic -- and it must never reduce 448 to make a check pass.

These run on the laptop: the tool's logic, exit codes and refusals are checked
without any GPU, LMDB or reserved list. What they cannot check here is a real
scan over the real datasets, which needs the HPC.
"""
import os
import subprocess
import sys

import pytest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PRETRAIN_DIR = os.path.dirname(TESTS_DIR)
MODEL_ROOT = os.path.dirname(PRETRAIN_DIR)
TOOLS = os.path.join(PRETRAIN_DIR, "tools")
HOLDOUT = os.path.join(TOOLS, "check_experimental_holdout.py")
VERIFIER = os.path.join(TOOLS, "verify_cmri_model_hpc.py")

EXIT_CLEAN, EXIT_LEAK, EXIT_ERROR, EXIT_UNRESOLVED = 0, 1, 2, 3


def run_tool(path, *args, cwd=None):
    return subprocess.run([sys.executable, path, *args], cwd=cwd or PRETRAIN_DIR,
                          capture_output=True, text=True, timeout=300)


# --------------------------------------------------------- P1-3 the holdout
def test_a_missing_reserved_list_is_unresolved_not_a_pass():
    """The failure mode that matters: reporting a clean holdout because there
    was nothing to check against."""
    r = run_tool(HOLDOUT)
    assert r.returncode == EXIT_UNRESOLVED, r.stdout + r.stderr
    assert "UNRESOLVED" in r.stdout
    assert "NOT a clean holdout" in r.stdout
    assert "clean —" not in r.stdout


def test_the_unresolved_receipt_cannot_be_mistaken_for_a_clean_one(tmp_path):
    import json

    out = tmp_path / "receipt.json"
    r = run_tool(HOLDOUT, "--json-out", str(out))
    assert r.returncode == EXIT_UNRESOLVED
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["status"] == "UNRESOLVED"
    assert payload["status"] != "clean"


def test_a_missing_reserved_file_is_an_error():
    r = run_tool(HOLDOUT, "--reserved", "no/such/file.csv")
    assert r.returncode == EXIT_ERROR


def test_a_reserved_list_with_no_data_to_scan_is_unresolved(tmp_path):
    lst = tmp_path / "reserved.csv"
    lst.write_text("smiles\nCCO\nCCN\n", encoding="utf-8")
    r = run_tool(HOLDOUT, "--reserved", str(lst))
    assert r.returncode == EXIT_UNRESOLVED
    assert "UNRESOLVED" in r.stdout + r.stderr


def test_the_expected_reserved_count_is_1056_and_a_mismatch_is_reported(tmp_path):
    lst = tmp_path / "reserved.csv"
    lst.write_text("smiles\nCCO\nCCN\nCCC\n", encoding="utf-8")
    r = run_tool(HOLDOUT, "--reserved", str(lst))
    assert "expected 1056 reserved identities, found 3" in r.stdout


def test_literal_only_matching_is_declared_degraded_without_rdkit(tmp_path):
    """Without rdkit a different spelling of a reserved molecule is missed, so
    a no-hit result is DEGRADED, never clean."""
    pytest.importorskip  # noqa: B018  (documented intent; no skip needed)
    try:
        import rdkit  # noqa: F401
        pytest.skip("rdkit present: canonical matching is available here")
    except ImportError:
        pass
    r = run_tool(HOLDOUT)
    assert "literal-only" in r.stdout


def test_arm_a_can_be_evaluated_on_lnpdb_without_lnpdb_entering_its_sampler():
    r = run_tool(HOLDOUT, "--verify-arm-a-eval")
    assert r.returncode == EXIT_CLEAN, r.stdout + r.stderr
    assert "does not touch its training sampler" in r.stdout


def test_the_arm_a_eval_check_reads_the_real_task_source():
    """It must be checking the shipped task, not a copy of its own."""
    src = open(HOLDOUT, encoding="utf-8").read()
    assert "unimol_contrastive_lipid_sources.py" in src
    assert "SourceWeightedLMDBDataset" in src
    assert "ConcatLMDBDataset" in src


def test_the_holdout_tool_writes_nothing_it_was_not_asked_for(tmp_path):
    before = set(os.listdir(TOOLS))
    run_tool(HOLDOUT)
    assert set(os.listdir(TOOLS)) == before


def test_validation_splits_refuse_to_evaluate_fewer_sets_silently():
    """The task raises when a configured valid split has no data, rather than
    dropping it: an arm must not quietly evaluate on less than its partner."""
    task = os.path.join(MODEL_ROOT, "unimol", "tasks",
                        "unimol_contrastive_lipid_sources.py")
    src = open(task, encoding="utf-8").read()
    assert "must not silently evaluate on fewer held-out sets" in src


# ------------------------------------------- P1-2 production-scale verification
def test_the_verifier_keeps_the_cheap_batch_8_diagnostic():
    r = run_tool(VERIFIER, "--help")
    assert "--smoke-batch-size" in r.stdout
    src = open(VERIFIER, encoding="utf-8").read()
    assert 'ap.add_argument("--smoke-batch-size", type=int, default=8' in src


def test_the_verifier_adds_a_production_scale_check_at_448():
    r = run_tool(VERIFIER, "--help")
    assert "--production-batch-size" in r.stdout
    src = open(VERIFIER, encoding="utf-8").read()
    assert 'ap.add_argument("--production-batch-size", type=int, default=448' in src
    assert "def check_production_scale" in src


def test_the_production_check_uses_the_production_precision():
    src = open(VERIFIER, encoding="utf-8").read()
    body = src[src.index("def check_production_scale"):src.index("# ------------------------------------------------------------------- check 8")]
    assert '"--fp16"' in body
    assert '"--fp16-init-scale", "4"' in body
    assert '"--fp16-scale-window", "256"' in body


def test_the_production_check_reports_peak_memory_and_catches_oom():
    src = open(VERIFIER, encoding="utf-8").read()
    body = src[src.index("def check_production_scale"):src.index("# ------------------------------------------------------------------- check 8")]
    assert "max_memory_allocated" in body
    assert "max_memory_reserved" in body
    assert "reset_peak_memory_stats" in body
    assert "out of memory" in body.lower()
    assert "peak_allocated_GiB" in body


def test_the_production_check_never_silently_reduces_the_group_size():
    """An OOM must be reported with the real number, not worked around."""
    src = open(VERIFIER, encoding="utf-8").read()
    body = src[src.index("def check_production_scale"):src.index("# ------------------------------------------------------------------- check 8")]
    assert "NOT reduced to make" in body
    # no fallback loop that retries at a smaller batch
    assert "batch_size // 2" not in body
    assert "for trial_batch" not in body


def test_both_checks_build_their_arm_arguments_from_one_definition():
    """Check 7 and check 9 must not drift into testing different models."""
    src = open(VERIFIER, encoding="utf-8").read()
    assert src.count("def arm_training_argv") == 1
    assert src.count("arm_training_argv(") >= 3   # definition + both call sites


def test_the_conformer_policy_is_passed_through_to_both_arm_checks():
    """Production restricts sampling to validated 3D conformer slots; a check
    run without that policy is exercising different data."""
    r = run_tool(VERIFIER, "--help")
    assert "--lipid-3d-view" in r.stdout
    assert "--lnpdb-3d-view" in r.stdout
    src = open(VERIFIER, encoding="utf-8").read()
    assert '"--lipid-3d-view", lipid_3d_view' in src
    assert '"--lnpdb-3d-view", lnpdb_3d_view' in src


def test_the_production_check_skips_rather_than_passes_without_a_gpu():
    """Peak device memory is the point; a CPU run must not report PASS."""
    r = run_tool(VERIFIER, "--stage", "login", "--skip", "5")
    assert "9. production-scale step at batch 448" in r.stdout
    line = [l for l in r.stdout.splitlines() if "9. production-scale" in l][-1]
    assert "SKIPPED" in line, line


def test_the_consolidated_report_counts_ten_checks():
    r = run_tool(VERIFIER, "--stage", "login", "--skip", "5")
    assert "10. CONSOLIDATED REPORT" in r.stdout


def test_a_skipped_check_is_never_reported_as_a_pass():
    r = run_tool(VERIFIER, "--stage", "login", "--skip", "5")
    assert "A SKIPPED check is not a pass" in r.stdout
    assert r.returncode != 0


def test_the_verifier_still_installs_nothing():
    """The read-only contract, re-asserted now that the tool has grown.

    Scoped to code that could EXECUTE an installer: the tool legitimately
    mentions `pip install -e` inside a diagnostic message that explains why an
    older tree is being imported."""
    offenders = []
    for i, line in enumerate(open(VERIFIER, encoding="utf-8"), 1):
        s = line.strip()
        if s.startswith("#") or s.startswith('"') or s.startswith("'"):
            continue
        if any(call in s for call in ("subprocess.run(", "subprocess.call(",
                                      "check_call(", "check_output(", "Popen(",
                                      "os.system(")):
            if any(tool in s for tool in ("pip", "conda", "mamba", "easy_install")):
                offenders.append(f"{i}: {s}")
    assert not offenders, "the verifier may execute an installer:\n" + "\n".join(offenders)


def test_the_header_row_of_a_single_column_reserved_list_is_not_a_molecule(tmp_path):
    """A one-column file still has a header; counting it as a reserved identity
    would inflate the set and compare a non-molecule against the data."""
    lst = tmp_path / "reserved.txt"
    lst.write_text("smiles\nCCO\nCCN\nCCC\n", encoding="utf-8")
    r = run_tool(HOLDOUT, "--reserved", str(lst))
    assert "found 3" in r.stdout, r.stdout

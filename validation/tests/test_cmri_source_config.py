"""CMRI_model Task 6: the source-resolution fix that replaces the silent fallback.

LOCAL tests against fixture directory trees. The registry check itself needs
torch and Uni-Core and is skipped here; what IS tested is the part that caused
the historical `KeyError: 'unimol_contrastive_pilot'` -- picking the wrong
checkout silently.

What is asserted
----------------
* an explicit, valid checkout resolves and reports which task modules it has;
* no checkout, a missing checkout, or an incomplete tree RAISES instead of
  falling back to a guess;
* the `-v2` ROLLBACK checkout is refused by default, with the audit's reason,
  and accepted only when explicitly allowed;
* a rollback tree really is missing the pilot task module, which is what the
  historical fallback selected;
* `required_tasks_for` reads each checkpoint's own recorded task name, so the
  preflight checks what this comparison actually needs;
* re-importing `unimol` from a different checkout in the same kernel is
  detected rather than silently running the wrong code.
"""
import json
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import cmri_source_config as C  # noqa: E402

ALL_TASKS = ["unimol_contrastive.py", "unimol_contrastive_continual.py",
             "unimol_contrastive_pilot.py", "unimol_contrastive_lipid_sources.py"]
ROLLBACK_TASKS = ["unimol_contrastive.py"]          # the -v2 tree predates the rest


def make_checkout(root, name, task_modules):
    d = root / name
    (d / "model" / "unimol" / "tasks").mkdir(parents=True)
    (d / "model" / "unimol" / "models").mkdir(parents=True)
    (d / "model" / "unimol" / "losses").mkdir(parents=True)
    (d / "model" / "unimol" / "__init__.py").write_text("", encoding="utf-8")
    (d / "model" / "unimol" / "models" / "unimol_contrastive.py").write_text("", encoding="utf-8")
    (d / "model" / "unimol" / "losses" / "unimol_contrastive.py").write_text("", encoding="utf-8")
    for module in task_modules:
        (d / "model" / "unimol" / "tasks" / module).write_text("", encoding="utf-8")
    return d


@pytest.fixture
def checkouts(tmp_path):
    return {
        "active": make_checkout(tmp_path, "CMRI_model/heart-molecular-pretraining", ALL_TASKS),
        "rollback": make_checkout(tmp_path, "heart-molecular-pretraining-v2", ROLLBACK_TASKS),
        "incomplete": make_checkout(tmp_path, "broken", []),
        "tmp": tmp_path,
    }


# ------------------------------------------------------------------ resolving
def test_an_explicit_valid_checkout_resolves(checkouts):
    out = C.resolve_source(checkouts["active"])
    assert out["source_checkout"] == str(checkouts["active"].resolve())
    assert out["user_dir"].endswith(os.path.join("model", "unimol"))
    assert "unimol_contrastive_pilot.py" in out["task_modules_present"]
    assert "unimol_contrastive_lipid_sources.py" in out["task_modules_present"]
    assert out["is_rollback_checkout"] is False


def test_no_checkout_raises_and_says_what_to_set(checkouts):
    with pytest.raises(C.SourceConfigError) as err:
        C.resolve_source(None)
    message = str(err.value)
    assert "CMRI_SOURCE_CHECKOUT" in message
    assert "candidate list" in message
    assert "-v2" in message


def test_a_missing_checkout_raises(checkouts):
    with pytest.raises(C.SourceConfigError, match="does not exist"):
        C.resolve_source(checkouts["tmp"] / "nowhere")


def test_an_incomplete_tree_raises_and_names_the_missing_files(checkouts):
    with pytest.raises(C.SourceConfigError) as err:
        C.resolve_source(checkouts["incomplete"])
    assert "not a usable source checkout" in str(err.value)
    assert "unimol_contrastive.py" in str(err.value)


# ------------------------------------------------------------------- rollback
def test_the_rollback_checkout_is_refused_by_default(checkouts):
    with pytest.raises(C.SourceConfigError) as err:
        C.resolve_source(checkouts["rollback"])
    message = str(err.value)
    assert "ROLLBACK" in message
    assert "PROJECT_PATH_AUDIT.md" in message
    assert "unimol_contrastive_pilot.py" in message


def test_the_rollback_checkout_is_accepted_only_when_explicitly_allowed(checkouts):
    out = C.resolve_source(checkouts["rollback"], allow_rollback=True)
    assert out["is_rollback_checkout"] is True


def test_the_rollback_tree_really_lacks_the_pilot_task(checkouts):
    """This is exactly what the historical fallback selected."""
    out = C.resolve_source(checkouts["rollback"], allow_rollback=True)
    assert "unimol_contrastive_pilot.py" not in out["task_modules_present"]
    # and the fallback's own test could not tell the two apart
    for key in ("active", "rollback"):
        assert (checkouts[key] / "model/unimol/tasks/unimol_contrastive.py").is_file()


def test_a_missing_unicore_checkout_raises(checkouts):
    with pytest.raises(C.SourceConfigError, match="Uni-Core checkout does not exist"):
        C.resolve_source(checkouts["active"], unicore=checkouts["tmp"] / "no-unicore")


# --------------------------------------------------------- required tasks
def test_required_tasks_come_from_each_checkpoint(tmp_path):
    for name in ("general.pt", "a.pt", "b.pt"):
        (tmp_path / name).write_bytes(b"x")
    recorded = {
        str(tmp_path / "general.pt"): {"args": {"task": "unimol_contrastive"}},
        str(tmp_path / "a.pt"): {"args": {"task": "unimol_contrastive_pilot"}},
        str(tmp_path / "b.pt"): {"args": {"task": "unimol_contrastive_pilot"}},
    }
    out = C.required_tasks_for(
        {"General": tmp_path / "general.pt", "A": tmp_path / "a.pt", "B": tmp_path / "b.pt"},
        torch_load=lambda p: recorded[str(p)])
    assert out == {"General": "unimol_contrastive", "A": "unimol_contrastive_pilot",
                   "B": "unimol_contrastive_pilot"}


def test_a_missing_checkpoint_is_reported_as_none(tmp_path):
    out = C.required_tasks_for({"A": tmp_path / "absent.pt"}, torch_load=lambda p: {})
    assert out == {"A": None}


def test_namespace_style_args_are_read(tmp_path):
    (tmp_path / "x.pt").write_bytes(b"x")
    ns = types.SimpleNamespace(task="unimol_contrastive_lipid_sources")
    out = C.required_tasks_for({"X": tmp_path / "x.pt"},
                               torch_load=lambda p: {"args": ns})
    assert out == {"X": "unimol_contrastive_lipid_sources"}


# ----------------------------------------------------------- import caching
def test_an_already_imported_unimol_from_elsewhere_is_detected(checkouts, monkeypatch):
    other = checkouts["rollback"] / "model" / "unimol" / "__init__.py"
    fake = types.ModuleType("unimol")
    fake.__file__ = str(other)
    monkeypatch.setitem(sys.modules, "unimol", fake)
    resolved = C.resolve_source(checkouts["active"])
    with pytest.raises(C.SourceConfigError) as err:
        C.install_import_path(resolved)
    assert "RESTART THE KERNEL" in str(err.value)
    assert "caches imports" in str(err.value)


def test_import_path_puts_the_model_root_first(checkouts, monkeypatch):
    monkeypatch.delitem(sys.modules, "unimol", raising=False)
    saved = list(sys.path)
    try:
        resolved = C.resolve_source(checkouts["active"])
        C.install_import_path(resolved)
        assert resolved["model_root"] in sys.path
        assert sys.path.index(resolved["model_root"]) <= 1
    finally:
        sys.path[:] = saved


# ------------------------------------------------------------------- the CLI
def test_cli_reports_a_valid_source(checkouts, capsys):
    assert C.main(["--checkout", str(checkouts["active"])]) == 0
    out = json.loads(capsys.readouterr().out.split("\n\n")[0])
    assert out["is_rollback_checkout"] is False


def test_cli_exits_two_on_a_rollback_checkout(checkouts, capsys):
    assert C.main(["--checkout", str(checkouts["rollback"])]) == 2
    assert "SOURCE CONFIGURATION ERROR" in capsys.readouterr().err


def test_cli_refuses_a_bad_checkpoint_spec(checkouts):
    with pytest.raises(SystemExit, match="LABEL=PATH"):
        C.main(["--checkout", str(checkouts["active"]), "--checkpoint", "justapath"])

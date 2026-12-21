"""CI spends runner time only on work somebody will read.

Every workflow a push triggers cancels the run a newer push supersedes: without a concurrency
group keyed on the ref, two pushes in a row queue two full runs, and the older one holds runners
(the organisation's few macOS runners above all) for work nobody will read.

A merge onto ``main`` does not repeat the CI jobs its pull request already ran over the same tree:
they consult substrax's already-tested action, pinned by commit, which compares only on a push.

No push or pull request waits on a macOS runner: the package builds on macOS nightly when ``main``
has moved, and on demand (``macos.yml``), as the release checklist runs it before a tag.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml


WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
GATE_JOB = "already_tested"
GATE_CONDITION = f"needs.{GATE_JOB}.outputs.skip != 'true'"
GATE_ACTION = re.compile(r"^avitai/substrax/\.github/actions/already-tested@[0-9a-f]{40}$")
GATED_WORKFLOWS = ("ci.yml",)
MACOS_RUNNER = "macos-15"
INPUT_RUNNER = "${{ inputs.os || 'ubuntu-latest' }}"
MAIN_MOVED = re.compile(r"^avitai/substrax/\.github/actions/main-moved@[0-9a-f]{40}$")


def _documents() -> dict[str, dict[str, Any]]:
    return {
        workflow.name: yaml.safe_load(workflow.read_text(encoding="utf-8"))
        for workflow in sorted(WORKFLOWS.glob("*.yml"))
    }


def _triggers(document: dict[str, Any]) -> dict[str, Any]:
    """The ``on`` mapping; PyYAML reads the bare key ``on`` as the boolean ``True``."""
    keys: dict[Any, Any] = document
    return keys.get("on") or keys.get(True) or {}


def test_every_workflow_a_push_triggers_cancels_the_run_it_supersedes() -> None:
    pushed = {name: doc for name, doc in _documents().items() if "push" in _triggers(doc)}
    assert pushed, "no workflow runs on push"
    for name, document in pushed.items():
        concurrency = document.get("concurrency")
        assert isinstance(concurrency, dict), f"{name} declares no concurrency group"
        assert "github.ref" in str(concurrency.get("group")), f"{name}'s group ignores the ref"
        assert concurrency.get("cancel-in-progress") is True, f"{name} keeps superseded runs"


def test_every_uv_cache_is_pruned_before_it_is_saved() -> None:
    """A saved uv cache holds only what uv built, not every wheel it downloaded.

    setup-uv prunes only when asked (``prune-cache`` defaults to false from v9); unpruned, the
    caches of the heavy extras grow to gigabytes each and evict the repository's other caches.
    """
    github = WORKFLOWS.parents[1] / ".github"
    documents = [
        *sorted(github.glob("workflows/*.yml")),
        *sorted(github.glob("actions/*/action.yml")),
    ]
    checked = 0
    unpruned: list[str] = []
    for path in documents:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        owners = {**document.get("jobs", {}), "runs": document.get("runs") or {}}
        for owner, body in owners.items():
            for step in body.get("steps", []):
                if not str(step.get("uses", "")).startswith("astral-sh/setup-uv@"):
                    continue
                checked += 1
                step_with = step.get("with") or {}
                if step_with.get("enable-cache") is False:
                    continue
                if step_with.get("prune-cache") is not True:
                    unpruned.append(f"{path.relative_to(WORKFLOWS.parents[1])}:{owner}")

    assert checked, "no setup-uv step found; the contract is reading the wrong files"
    assert unpruned == [], f"setup-uv steps saving an unpruned cache: {unpruned}"


def _workflow_jobs(name: str) -> dict[str, dict[str, Any]]:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))["jobs"]


@pytest.mark.parametrize("name", GATED_WORKFLOWS)
def test_the_gate_compares_only_on_a_push(name: str) -> None:
    """A manual run re-measures on purpose; only a merge repeats a pull request."""
    gate = _workflow_jobs(name)[GATE_JOB]
    steps = [step for step in gate["steps"] if "already-tested" in str(step.get("uses", ""))]

    assert [step.get("if") for step in steps] == ["github.event_name == 'push'"]
    assert steps[0]["id"] in gate["outputs"]["skip"]


@pytest.mark.parametrize("name", GATED_WORKFLOWS)
def test_the_gate_is_the_shared_action_pinned_to_a_commit(name: str) -> None:
    """The compare is substrax's already-tested action, pinned by a full commit SHA.

    The action finds the pull request a push merged (squash or rebase) and skips only when that
    pull request tested this tree and every one of its checks succeeded; its rules are tested in
    substrax. A full commit SHA pins exactly the code that runs.
    """
    steps = _workflow_jobs(name)[GATE_JOB]["steps"]
    compare = next(step for step in steps if step.get("id") == "compare")

    assert GATE_ACTION.match(compare.get("uses", "")), compare.get("uses")
    assert "run" not in compare, "the gate runs the shared action, not an inline script"


@pytest.mark.parametrize("name", GATED_WORKFLOWS)
def test_every_job_that_repeats_the_pull_request_consults_the_gate(name: str) -> None:
    jobs = _workflow_jobs(name)
    ungated = sorted(
        job_id
        for job_id, job in jobs.items()
        if job_id != GATE_JOB
        and (job.get("if") != GATE_CONDITION or GATE_JOB not in job.get("needs", []))
    )

    assert ungated == [], f"{name}: these repeat the pull request without the gate: {ungated}"


@pytest.mark.parametrize("name", GATED_WORKFLOWS)
def test_an_unanswered_gate_leaves_the_work_running(name: str) -> None:
    """An empty output (no compare, or a lookup that failed) reads as "test it"."""
    for job_id, job in _workflow_jobs(name).items():
        if job_id == GATE_JOB:
            continue
        text = yaml.safe_dump(job)
        assert "outputs.skip == " not in text, f"{job_id} tests the gate for equality"
        assert "outputs.skip != 'false'" not in text, f"{job_id} runs only on an explicit false"


def macos_on_push_violations(document: dict[str, Any]) -> list[str]:
    """Return the jobs of a push or pull-request workflow that could take a macOS runner."""
    triggers = _triggers(document)
    if not {"push", "pull_request"} & set(triggers):
        return []
    call = triggers.get("workflow_call") or {}
    allowed = {"ubuntu-latest", "ubuntu-slim", "ubuntu-latest-m"}
    if "os" in (call.get("inputs") or {}):
        allowed.add(INPUT_RUNNER)
    problems = []
    for name, job in (document.get("jobs") or {}).items():
        if "steps" not in job:
            continue
        if job.get("runs-on") not in allowed:
            problems.append(f"{name} runs on {job.get('runs-on')}")
        if "macos" in yaml.safe_dump(job.get("strategy", {})):
            problems.append(f"{name} has a macOS matrix leg")
    return problems


def test_no_push_or_pull_request_takes_a_macos_runner() -> None:
    """macOS runners are scarce and queue for hours, so no push or pull request waits on one.

    A workflow that macos.yml calls takes its runner as an input that defaults to ubuntu.
    """
    documents = _documents()
    assert any("push" in _triggers(doc) for doc in documents.values()), "no workflow on push"
    violations = {name: macos_on_push_violations(doc) for name, doc in documents.items()}

    assert {name: found for name, found in violations.items() if found} == {}


@pytest.mark.parametrize(
    "job",
    [
        {"runs-on": MACOS_RUNNER, "steps": []},
        {
            "runs-on": "${{ matrix.os }}",
            "strategy": {"matrix": {"os": ["ubuntu-latest", MACOS_RUNNER]}},
            "steps": [],
        },
        {"runs-on": INPUT_RUNNER, "steps": []},
    ],
    ids=["a macOS runner", "a macOS matrix leg", "a runner input nothing declares"],
)
def test_the_macos_check_flags_each_way_onto_a_macos_runner(job: dict[str, Any]) -> None:
    """The control: each way of putting a push or pull request on macOS is reported."""
    document: dict[str, Any] = {"on": {"push": None}, "jobs": {"build": job}}

    assert macos_on_push_violations(document) != []


def test_macos_builds_nightly_when_main_has_moved_and_on_demand() -> None:
    """The macOS build runs on a schedule and by hand, and stands down on a quiet night.

    The compare is substrax's main-moved action, pinned by commit; only a scheduled run compares.
    The build is build-verification.yml itself, called with the macOS runner.
    """
    document = _documents()["macos.yml"]
    jobs = document["jobs"]
    compare = jobs["main_moved"]["steps"]
    build = jobs["build"]

    assert set(_triggers(document)) == {"schedule", "workflow_dispatch"}
    assert len(compare) == 1
    assert MAIN_MOVED.match(str(compare[0]["uses"])), compare[0]["uses"]
    assert compare[0]["with"] == {"workflow": "macos.yml"}
    assert document["permissions"]["actions"] == "read"
    assert build["uses"] == "./.github/workflows/build-verification.yml"
    assert build["with"] == {"os": MACOS_RUNNER}
    assert build["needs"] == "main_moved"
    assert build["if"] == "needs.main_moved.outputs.unchanged != 'true'"


def test_the_build_takes_its_runner_from_the_caller() -> None:
    """build-verification.yml builds on ubuntu unless macos.yml passes another runner."""
    document = _documents()["build-verification.yml"]
    call = _triggers(document)["workflow_call"]
    job = document["jobs"]["build"]

    assert call["inputs"]["os"]["default"] == "ubuntu-latest"
    assert job["runs-on"] == INPUT_RUNNER
    assert "os" not in job["strategy"]["matrix"]

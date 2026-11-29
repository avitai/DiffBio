"""DiffBio's ``nnx.Module`` classes against substrax's NNX conformance checks.

``cases.py`` says how to build and call each class covered so far; each runs every check of
``substrax.testing.nnx_conformance.CHECKS`` whose claim it makes. ``known_failures.py`` lists
the checks a case is known to fail, each with its defect, as strict expected failures. The layout
follows artifex's ``tests/artifex/nnx_conformance``.
"""

import pytest
from substrax.testing.nnx_conformance import CHECKS, ConformanceError

from tests.nnx_conformance.cases import all_cases
from tests.nnx_conformance.known_failures import KNOWN_FAILURES

CASES = all_cases()


def _parameters() -> list[pytest.param]:
    parameters = []
    for name, case in sorted(CASES.items()):
        for check, (_, applies) in sorted(CHECKS.items()):
            if not applies(case):
                continue
            reason = KNOWN_FAILURES.get((name, check))
            marks = (
                [pytest.mark.xfail(strict=True, raises=ConformanceError, reason=reason)]
                if reason
                else []
            )
            parameters.append(
                pytest.param(name, check, id=f"{name.rsplit('.', 1)[1]}-{check}", marks=marks)
            )
    return parameters


@pytest.mark.parametrize(("name", "check"), _parameters())
def test_module_conforms(name: str, check: str) -> None:
    """The case's module has the property the check requires."""
    run, _ = CHECKS[check]
    run(CASES[name])


def test_every_known_failure_names_a_case_and_a_check_that_runs() -> None:
    """An entry for a case or check that no longer exists, or that never runs, is stale."""
    stale = [
        (name, check)
        for name, check in KNOWN_FAILURES
        if name not in CASES or check not in CHECKS or not CHECKS[check][1](CASES[name])
    ]
    assert stale == []

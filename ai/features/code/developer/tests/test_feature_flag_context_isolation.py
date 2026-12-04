"""Check that the root ``conftest.py`` stops feature flags from leaking between tests.

Feature tests do not load ``tests/conftest.py``, so only the root ``conftest.py`` protects this tree. A leak shows up
only when two tests run one after the other in the same process. That is not guaranteed for tests of this file under
xdist or random ordering. So the leaking test and the checking test run as inner tests of ``pytester`` instead, in a
fixed order in one process.
"""

from pathlib import Path

import pytest

from lib.feature_flags.context import current_feature_flag_context, is_feature_enabled

pytest_plugins = ["pytester"]

ROOT_CONFTEST = Path(__file__).parents[5] / "conftest.py"

INNER_TESTS = """
from lib.feature_flags.context import current_feature_flag_context


def test_1_sets_flag_without_reset():
    assert current_feature_flag_context.get() == set()
    current_feature_flag_context.set({"leaked_flag"})


def test_2_starts_without_flags():
    assert current_feature_flag_context.get() == set()
"""


@pytest.mark.parametrize(
    ("conftest_source", "expected_outcomes"),
    [
        # Control: without the fixture the flag leaks, so the inner check fails.
        ("", {"passed": 1, "failed": 1}),
        (ROOT_CONFTEST.read_text(), {"passed": 2}),
    ],
    ids=["without_reset_fixture", "root_conftest"],
)
def test_bare_set_does_not_leak_into_next_test(
    pytester: pytest.Pytester, conftest_source, expected_outcomes
):
    pytester.makeconftest(conftest_source)
    pytester.makepyfile(INNER_TESTS)

    result = pytester.runpytest_inprocess("-p", "no:randomly", "-p", "no:xdist")

    result.assert_outcomes(**expected_outcomes)


def test_enable_feature_flags_restores_context(enable_feature_flags):
    assert current_feature_flag_context.get() == set()

    with enable_feature_flags("a", "b"):
        assert is_feature_enabled("a")
        assert is_feature_enabled("b")

    assert current_feature_flag_context.get() == set()


def test_enable_feature_flags_restores_context_on_error(enable_feature_flags):
    with pytest.raises(RuntimeError):
        with enable_feature_flags("a"):
            raise RuntimeError("boom")

    assert not is_feature_enabled("a")

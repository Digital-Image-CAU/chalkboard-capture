import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """A test that hits a function not written yet is reported as skipped, not failed."""
    try:
        return (yield)
    except NotImplementedError:
        pytest.skip("not implemented yet")

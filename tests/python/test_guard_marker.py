from pathlib import Path

import pytest

CONFTEST = Path(__file__).with_name("conftest.py").read_text()


def run_guarded_test(pytester, marker_arguments):
    pytester.makeconftest(CONFTEST)
    pytester.makepyfile(f"""
        import pytest

        @pytest.mark.guard({marker_arguments})
        def test_guarded():
            pass
        """)
    return pytester.runpytest("--strict-markers")


@pytest.mark.parametrize("arguments", ['"G1"', '"G17"'])
def test_known_guard_ids_are_accepted(pytester, arguments):
    run_guarded_test(pytester, arguments).assert_outcomes(passed=1)


@pytest.mark.parametrize("arguments", ['"G0"', '"G18"', '"g1"', "", '"G1", "G2"'])
def test_unknown_guard_ids_stop_the_run(pytester, arguments):
    result = run_guarded_test(pytester, arguments)
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*guard takes one id from G1 to G17*"])

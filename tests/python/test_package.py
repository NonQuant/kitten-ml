from importlib.metadata import version

import kittenlearn


def test_version_matches_the_installed_distribution():
    assert kittenlearn.__version__ == version("kitten-learn")


def test_star_import_does_not_leak_the_extension_module():
    namespace = {}
    exec("from kittenlearn import *", namespace)
    assert "_core" not in namespace

"""Core imports and the optional molecular dynamics feature boundary."""

from substrax.testing import run_python


def test_core_imports_without_jax_md() -> None:
    """The base package can import with the molecular dynamics backend absent."""
    run_python(
        "import sys\n"
        "sys.modules['jax_md'] = None\n"
        "import diffbio\n"
        "import diffbio.operators\n"
        "assert not hasattr(diffbio.operators, 'molecular_dynamics')\n",
        timeout=60,
    ).check()


def test_explicit_md_import_names_the_missing_extra() -> None:
    """An explicit MD import gives the installation hint when JAX-MD is absent."""
    run_python(
        "import sys\n"
        "sys.modules['jax_md'] = None\n"
        "try:\n"
        "    import diffbio.operators.molecular_dynamics\n"
        "except ImportError as error:\n"
        "    assert 'diffbio[md]' in str(error), str(error)\n"
        "else:\n"
        "    raise AssertionError('molecular dynamics imported without JAX-MD')\n",
        timeout=60,
    ).check()


def test_core_does_not_import_the_installed_md_feature() -> None:
    """Keep the parent import lean even when JAX-MD is available."""
    run_python(
        "from importlib.util import find_spec\n"
        "import sys\n"
        "assert find_spec('jax_md') is not None\n"
        "import diffbio.operators\n"
        "assert 'jax_md' not in sys.modules\n"
        "assert not hasattr(diffbio.operators, 'molecular_dynamics')\n",
        timeout=60,
    ).check()


def test_md_import_does_not_mask_a_missing_transitive_package() -> None:
    """Retain the original error identity when JAX-MD itself has a missing dependency."""
    run_python(
        "from importlib.abc import MetaPathFinder\n"
        "import sys\n"
        "class MissingBackendDependency(MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'jax_md':\n"
        "            raise ModuleNotFoundError(name='missing_md_dependency')\n"
        "sys.meta_path.insert(0, MissingBackendDependency())\n"
        "try:\n"
        "    import diffbio.operators.molecular_dynamics\n"
        "except ModuleNotFoundError as error:\n"
        "    assert error.name == 'missing_md_dependency'\n"
        "else:\n"
        "    raise AssertionError('the transitive import unexpectedly succeeded')\n",
        timeout=60,
    ).check()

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

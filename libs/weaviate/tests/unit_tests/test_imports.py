"""Test package metadata and imports."""

import importlib.metadata

import langchain_weaviate


def test_version_matches_package_metadata() -> None:
    """__version__ is derived from the installed distribution."""
    assert langchain_weaviate.__version__ == importlib.metadata.version(
        "langchain-weaviate"
    )


def test_all_exports() -> None:
    """Every name in __all__ is available on the package."""
    for name in langchain_weaviate.__all__:
        assert hasattr(langchain_weaviate, name)

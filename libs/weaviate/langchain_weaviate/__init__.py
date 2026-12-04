from langchain_weaviate.vectorstores import WeaviateVectorStore, _integration_version

__version__ = _integration_version()

__all__ = [
    "WeaviateVectorStore",
    "__version__",
]

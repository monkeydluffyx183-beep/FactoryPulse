from factorypulse.copilot import DEFAULT_DOCUMENTS, QdrantRetriever


def ingest(url: str, collection: str = "maintenance_docs") -> int:
    return QdrantRetriever(url, collection).add_documents(DEFAULT_DOCUMENTS)

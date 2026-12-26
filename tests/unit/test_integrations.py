import math
from unittest.mock import patch

from factorypulse.copilot import DEFAULT_DOCUMENTS, QdrantRetriever, hash_embedding
from factorypulse.registry import track_training


def test_hashed_embedding_is_deterministic_and_normalized():
    first = hash_embedding("bearing vibration inspection")
    second = hash_embedding("bearing vibration inspection")
    assert first == second
    assert len(first) == 128
    assert math.isclose(sum(value * value for value in first), 1.0)


def test_qdrant_adapter_indexes_and_retrieves_documents():
    retriever = QdrantRetriever("http://qdrant.invalid")
    calls = []

    def request(method, path, payload=None):
        calls.append((method, path, payload))
        if method == "POST":
            document = DEFAULT_DOCUMENTS[0]
            return {
                "result": [
                    {
                        "score": 0.9,
                        "payload": {
                            "document_id": document.id,
                            "title": document.title,
                            "content": document.content,
                            "source": document.source,
                        },
                    }
                ]
            }
        return {}

    with patch.object(retriever, "_request", side_effect=request):
        assert retriever.add_documents(DEFAULT_DOCUMENTS) == len(DEFAULT_DOCUMENTS)
        results = retriever.retrieve("bearing vibration")
    assert results[0].document.id == "vibration-bearing"
    assert any(call[1].endswith("/points?wait=true") for call in calls)


def test_mlflow_hook_is_off_by_default():
    result = track_training("model.json", {"rows": 2}, enabled=False)
    assert result["backend"] == "local"

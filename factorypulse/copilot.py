"""Grounded maintenance copilot and a local retrieval-augmented generator.

The default copilot is deterministic: it retrieves maintenance documentation,
attaches citations to every recommendation, and never invents a diagnosis when
no evidence is available.  An optional LLM adapter can replace the response
formatter without changing the tools or retrieval layer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import urllib.request
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from .domain import Alert, Machine, WorkOrder
from .storage import SQLiteStorage


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    content: str
    source: str = "FactoryPulse maintenance handbook"
    metadata: dict[str, Any] = field(default_factory=dict)

    def citation(self, snippet: str | None = None) -> dict[str, Any]:
        return {
            "source": self.source,
            "document_id": self.id,
            "title": self.title,
            "text_snippet": snippet or self.content[:240],
        }


DEFAULT_DOCUMENTS: tuple[Document, ...] = (
    Document(
        "vibration-bearing",
        "Bearing vibration inspection",
        "Inspect bearing vibration trends before replacing a component. Compare the current spectrum with the machine baseline, check mounting and lubrication, and record the operating load. A single high reading is not sufficient evidence for replacement.",
        metadata={"topic": "vibration", "safety": "lockout-tagout"},
    ),
    Document(
        "lubrication",
        "Lubrication and contamination control",
        "Verify oil or grease level, viscosity, and contamination before adjusting lubrication. Use the lubricant specified by the equipment manufacturer and follow the site lockout-tagout procedure.",
        metadata={"topic": "lubrication"},
    ),
    Document(
        "thermal",
        "Thermal anomaly response",
        "Investigate sustained temperature increases by checking cooling, airflow, load, and sensor placement. Allow the machine to stabilize and compare with similar operating conditions before assigning a failure mode.",
        metadata={"topic": "temperature"},
    ),
    Document(
        "rul",
        "Remaining useful life planning",
        "Use remaining useful life as a planning signal rather than an exact failure time. Confirm the result with inspection and production constraints, and schedule a maintenance review when the forecast enters the warning window.",
        metadata={"topic": "rul"},
    ),
    Document(
        "safety",
        "Safe maintenance work orders",
        "A work order should include the asset, observed evidence, recommended inspection, required parts, priority, and citations. Technicians must apply the site safety procedure and approve the work before execution.",
        metadata={"topic": "work-order"},
    ),
    Document(
        "drift",
        "Model drift review",
        "When input feature distributions drift, validate the model on a labelled sample and review the training pipeline before changing thresholds. Record the drift metric and the reviewer decision.",
        metadata={"topic": "drift"},
    ),
)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


@dataclass
class RetrievalResult:
    document: Document
    score: float
    snippet: str


class LocalRetriever:
    """Small TF-IDF-like retriever suitable for manuals and runbooks."""

    def __init__(self, documents: Iterable[Document] = DEFAULT_DOCUMENTS) -> None:
        self.documents = list(documents)
        self._document_frequencies: dict[str, int] = {}
        for document in self.documents:
            for token in set(_tokens(document.title + " " + document.content)):
                self._document_frequencies[token] = self._document_frequencies.get(token, 0) + 1

    def retrieve(self, query: str, k: int = 3) -> list[RetrievalResult]:
        query_tokens = _tokens(query)
        if not query_tokens:
            return []
        results: list[RetrievalResult] = []
        for document in self.documents:
            tokens = _tokens(document.title + " " + document.content)
            token_set = set(tokens)
            overlap = sum(1 for token in query_tokens if token in token_set)
            if not overlap:
                continue
            idf = sum(
                math.log((len(self.documents) + 1) / (1 + self._document_frequencies.get(token, 0)))
                for token in query_tokens
            )
            title_boost = sum(1 for token in _tokens(document.title) if token in query_tokens)
            score = overlap / max(1, len(query_tokens)) + 0.15 * title_boost + 0.01 * idf
            # Return a useful excerpt around the first matching query term.
            lower = document.content.lower()
            position = next((lower.find(token) for token in query_tokens if lower.find(token) >= 0), 0)
            start = max(0, position - 80)
            snippet = document.content[start : start + 260]
            results.append(RetrievalResult(document, score, snippet))
        return sorted(results, key=lambda r: (-r.score, r.document.id))[: max(1, k)]


class DocumentStore(Protocol):
    def retrieve(self, query: str, k: int = 3) -> list[RetrievalResult]: ...


def hash_embedding(text: str, dimensions: int = 128) -> list[float]:
    """Create a deterministic, normalized hashed token embedding.

    This is intentionally a lightweight local embedding for demos and tests;
    production deployments can replace it with their embedding model while
    keeping the Qdrant collection and retriever interface.
    """
    vector = [0.0] * dimensions
    for token in _tokens(text):
        digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
        number = int.from_bytes(digest, "big")
        index = number % dimensions
        vector[index] += 1.0 if number & 1 else -1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


class QdrantRetriever:
    """Optional Qdrant HTTP vector store with local hashed embeddings."""

    def __init__(self, url: str, collection: str = "maintenance_docs", dimensions: int = 128) -> None:
        self.url = url.rstrip("/")
        self.collection = collection
        self.dimensions = dimensions

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            self.url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            body = response.read()
            return json.loads(body) if body else {}

    def ensure_collection(self) -> None:
        try:
            self._request("GET", f"/collections/{self.collection}")
            return
        except Exception:
            self._request(
                "PUT",
                f"/collections/{self.collection}",
                {"vectors": {"size": self.dimensions, "distance": "Cosine"}},
            )

    def add_documents(self, documents: Iterable[Document]) -> int:
        self.ensure_collection()
        points = []
        for document in documents:
            points.append(
                {
                    "id": str(uuid.uuid5(uuid.NAMESPACE_URL, document.id)),
                    "vector": hash_embedding(document.title + " " + document.content, self.dimensions),
                    "payload": {
                        "document_id": document.id,
                        "title": document.title,
                        "content": document.content,
                        "source": document.source,
                        "metadata": document.metadata,
                    },
                }
            )
        if points:
            self._request("PUT", f"/collections/{self.collection}/points?wait=true", {"points": points})
        return len(points)

    def retrieve(self, query: str, k: int = 3) -> list[RetrievalResult]:
        response = self._request(
            "POST",
            f"/collections/{self.collection}/points/search",
            {
                "vector": hash_embedding(query, self.dimensions),
                "limit": max(1, k),
                "with_payload": True,
            },
        )
        results = []
        for item in response.get("result", []):
            payload = item.get("payload", {})
            document = Document(
                id=str(payload.get("document_id", "unknown")),
                title=str(payload.get("title", "Document")),
                content=str(payload.get("content", "")),
                source=str(payload.get("source", "Qdrant")),
                metadata=payload.get("metadata", {}),
            )
            results.append(RetrievalResult(document, float(item.get("score", 0.0)), document.content[:260]))
        return results


class Copilot:
    """Intent router plus evidence gathering and grounded response generation."""

    def __init__(self, storage: SQLiteStorage, retriever: DocumentStore | None = None) -> None:
        self.storage = storage
        self.retriever = retriever or LocalRetriever()

    @classmethod
    def from_env(cls, storage: SQLiteStorage) -> Copilot:
        """Build a copilot, optionally using Qdrant when explicitly enabled."""
        if os.environ.get("RAG_BACKEND", "local").lower() == "qdrant":
            try:
                retriever = QdrantRetriever(
                    os.environ.get("QDRANT_URL", "http://localhost:6333"),
                    os.environ.get("QDRANT_COLLECTION", "maintenance_docs"),
                )
                retriever.add_documents(DEFAULT_DOCUMENTS)
                return cls(storage, retriever)
            except Exception as exc:
                logging.getLogger(__name__).warning("Qdrant unavailable (%s); using local retrieval", exc)
        return cls(storage)

    def classify_intent(self, message: str) -> str:
        text = message.lower()
        if any(word in text for word in ("work order", "work-order", "repair", "parts", "schedule")):
            return "work_order"
        if any(word in text for word in ("rul", "remaining life", "life remaining", "forecast")):
            return "rul"
        if any(word in text for word in ("drift", "model", "accuracy")):
            return "drift"
        if any(
            word in text for word in ("anomaly", "vibration", "temperature", "failure", "diagnose", "why")
        ):
            return "diagnosis"
        if any(word in text for word in ("health", "status", "fleet", "alert")):
            return "status"
        return "general"

    def _machine_context(self, machine_id: str | None) -> tuple[Machine | None, list[Alert], dict[str, Any]]:
        machines = self.storage.list_machines()
        machine = self.storage.get_machine(machine_id) if machine_id else (machines[0] if machines else None)
        selected_id = machine.machine_id if machine else machine_id
        alerts = self.storage.list_alerts(machine_id=selected_id, limit=5) if selected_id else []
        predictions = self.storage.list_predictions(machine_id=selected_id, limit=1) if selected_id else []
        latest = predictions[0].to_dict() if predictions else {}
        return machine, alerts, latest

    def answer(
        self, message: str, machine_id: str | None = None, create_work_order: bool = False
    ) -> dict[str, Any]:
        intent = self.classify_intent(message)
        machine, alerts, prediction = self._machine_context(machine_id)
        selected_id = machine.machine_id if machine else machine_id or "unknown"
        retrieved = self.retriever.retrieve(message + " " + intent, k=3)
        citations = [r.document.citation(r.snippet) for r in retrieved]
        evidence = {
            "machine": machine.to_dict() if machine else None,
            "latest_prediction": prediction,
            "open_alerts": [a.to_dict() for a in alerts if a.status == "open"],
            "retrieved_documents": [r.document.id for r in retrieved],
        }
        if intent == "work_order" or create_work_order:
            order = self._make_work_order(selected_id, machine, prediction, alerts, retrieved)
            order.id = self.storage.create_work_order(order)
            self.storage.audit(
                "work_order_created", "work_order", str(order.id), detail={"machine_id": selected_id}
            )
            return {
                "intent": intent,
                "message": order.diagnosis,
                "response": f"Draft work order #{order.id} for {selected_id}: {order.recommended_action}",
                "citations": citations,
                "work_order": order.to_dict(),
                "evidence": evidence,
            }
        if not machine and not prediction and not retrieved:
            response = "I could not find enough plant evidence to answer that request. Add a machine or provide a maintenance document first."
        elif intent == "status":
            response = self._status_response(machine, prediction, alerts)
        elif intent == "rul":
            rul = prediction.get("rul_hours")
            response = (
                (
                    f"The latest RUL estimate for {selected_id} is {rul:.1f} hours. "
                    "Confirm this planning estimate with an inspection before scheduling work."
                )
                if rul is not None
                else f"No RUL prediction is available for {selected_id} yet."
            )
        elif intent == "drift":
            response = "Review the latest drift reports and validate on labelled data before changing model thresholds."
        else:
            response = self._diagnosis_response(selected_id, prediction, alerts, retrieved)
        return {
            "intent": intent,
            "message": response,
            "response": response,
            "citations": citations,
            "evidence": evidence,
            "work_order": None,
        }

    def _status_response(
        self, machine: Machine | None, prediction: Mapping[str, Any], alerts: list[Alert]
    ) -> str:
        if not machine:
            return "No machines are registered yet. Seed the demo assets or add a machine through the API."
        open_alerts = [a for a in alerts if a.status == "open"]
        health = prediction.get("health_score")
        health_text = f" Latest health score is {health:.1f}/100." if health is not None else ""
        return f"{machine.machine_id} ({machine.location}) has {len(open_alerts)} open alert(s).{health_text}"

    def _diagnosis_response(
        self,
        machine_id: str,
        prediction: Mapping[str, Any],
        alerts: list[Alert],
        retrieved: list[RetrievalResult],
    ) -> str:
        if not prediction and not alerts:
            return f"No telemetry prediction or alert is available for {machine_id}. Send a telemetry batch and try again."
        anomaly = prediction.get("anomaly_score")
        failure = prediction.get("failure_mode")
        parts = []
        if anomaly is not None:
            parts.append(f"anomaly score {anomaly:.2f}")
        if failure and failure != "unknown":
            parts.append(f"leading failure hypothesis {failure}")
        if alerts:
            parts.append(f"{len([a for a in alerts if a.status == 'open'])} open alert(s)")
        observation = ", ".join(parts) if parts else "maintenance evidence"
        if retrieved:
            return f"For {machine_id}, the available evidence shows {observation}. {retrieved[0].document.content}"
        return f"For {machine_id}, the available evidence shows {observation}. No matching manual passage was found; inspect the asset before assigning a cause."

    def _make_work_order(
        self,
        machine_id: str,
        machine: Machine | None,
        prediction: Mapping[str, Any],
        alerts: list[Alert],
        retrieved: list[RetrievalResult],
    ) -> WorkOrder:
        priority = "high" if any(a.severity == "critical" for a in alerts) else "medium"
        if (prediction.get("anomaly_score") or 0) >= 0.75 or (prediction.get("failure_prob") or 0) >= 0.7:
            priority = "high"
        diagnosis = self._diagnosis_response(machine_id, prediction, alerts, retrieved)
        action = (
            retrieved[0].document.content
            if retrieved
            else "Inspect the asset and collect a fresh sensor baseline before deciding on replacement."
        )
        return WorkOrder(
            machine_id=machine_id,
            title=f"Inspect {machine_id} maintenance signal",
            diagnosis=diagnosis,
            recommended_action=action,
            priority=priority,
            parts_needed=[{"item": "Inspection kit", "quantity": 1}] if not retrieved else [],
            citations=[r.document.citation(r.snippet) for r in retrieved],
            alert_id=alerts[0].id if alerts else None,
        )

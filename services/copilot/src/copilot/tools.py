"""Copilot tools with bounded evidence collection."""

from factorypulse.copilot import LocalRetriever


def search_documents(query: str, k: int = 3):
    return [
        {"document_id": r.document.id, "score": r.score, "snippet": r.snippet}
        for r in LocalRetriever().retrieve(query, k=k)
    ]


def machine_context(storage, machine_id: str | None = None):
    machines = storage.list_machines()
    machine = storage.get_machine(machine_id) if machine_id else (machines[0] if machines else None)
    if not machine:
        return None
    return {
        "machine": machine.to_dict(),
        "prediction": [p.to_dict() for p in storage.list_predictions(machine.machine_id, 1)],
        "alerts": [a.to_dict() for a in storage.list_alerts(machine.machine_id, status="open")],
    }

#!/usr/bin/env python3
"""Index maintenance documents locally or into Qdrant."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factorypulse.copilot import DEFAULT_DOCUMENTS, QdrantRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("local", "qdrant"), default="local")
    parser.add_argument("--url", default="http://localhost:6333")
    parser.add_argument("--collection", default="maintenance_docs")
    parser.add_argument("--output", default="data/maintenance_docs.json")
    args = parser.parse_args()
    if args.backend == "qdrant":
        retriever = QdrantRetriever(args.url, args.collection)
        count = retriever.add_documents(DEFAULT_DOCUMENTS)
        print(f"Indexed {count} documents in Qdrant collection {args.collection}")
    else:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                [
                    {"id": d.id, "title": d.title, "content": d.content, "source": d.source}
                    for d in DEFAULT_DOCUMENTS
                ],
                indent=2,
            )
        )
        print(f"Wrote {len(DEFAULT_DOCUMENTS)} documents to {target}")


if __name__ == "__main__":
    main()

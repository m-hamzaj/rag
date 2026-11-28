"""Copies the live Chroma index (the docker-compose `db` server) into an
on-disk snapshot at deploy/chroma_index/, which Dockerfile.api bakes into
the deployed API image.

Why a snapshot instead of a hosted Chroma server: the deployed API only
ever reads, the corpus is 126 articles, and a server would cost money
around the clock for a demo. The tradeoff is that the cloud copy only
changes when this script is re-run and the image rebuilt.

Embeddings are copied as stored, never recomputed, so the cloud answers
from exactly the vectors eval.py measured.

Run (with `docker compose up -d db` running):
    python scripts/export_index.py
"""

import shutil
import sys
from pathlib import Path

import chromadb
from chromadb.config import Settings

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import db  # noqa: E402  (needs the path insert above)
from rag.config import CHROMA_COLLECTION_NAME  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "deploy" / "chroma_index"
BATCH = 1000  # well under Chroma's per-call limit


def main() -> None:
    if db.CHROMA_PATH:
        sys.exit("Unset CHROMA_PATH: this reads from the Chroma server and writes the snapshot.")

    chunks = db.get_all_chunks()
    if not chunks:
        sys.exit("The Chroma server has no chunks. Run ingest first.")

    if OUT.exists():
        shutil.rmtree(OUT)
    client = chromadb.PersistentClient(path=str(OUT), settings=Settings(anonymized_telemetry=False))
    collection = client.create_collection(
        CHROMA_COLLECTION_NAME, metadata=db._COLLECTION_METADATA, embedding_function=None
    )
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i : i + BATCH]
        collection.add(
            ids=[db._chunk_id(c["document_url"], c["chunk_index"]) for c in batch],
            embeddings=[c["embedding"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[
                {"document_url": c["document_url"], "document_title": c["document_title"], "chunk_index": c["chunk_index"]}
                for c in batch
            ],
        )

    copied = collection.count()
    if copied != len(chunks):
        sys.exit(f"Copied {copied} of {len(chunks)} chunks. Snapshot is incomplete.")
    articles = len({c["document_url"] for c in chunks})
    print(f"Exported {copied} chunks from {articles} articles to {OUT}")


if __name__ == "__main__":
    main()

import hashlib
from datetime import datetime
from pathlib import Path

import chromadb

from src.llm import embed

# Always inside the project folder, no matter where the program is started from
DB_PATH = str(Path(__file__).parent.parent / "chroma_db")
BATCH_SIZE = 32  # chunks embedded per Ollama call


def make_chat_id(chat_text, settings):
    # Same chat + same settings -> same id, so an indexed chat is reused instead of embedded again.
    # Settings (chunk size, model...) are included so changing them builds a fresh index.
    # Old indexes stay in chroma_db/; delete that folder any time to free space (it is rebuilt automatically).
    digest = hashlib.sha256((chat_text + settings).encode()).hexdigest()
    return "chat_" + digest[:16]


def get_collection(chat_id, db_path=DB_PATH):
    client = chromadb.PersistentClient(path=db_path)
    # embedding_function=None: we make the vectors ourselves with Ollama
    # cosine: compare vectors by direction (meaning), the usual choice for text
    return client.get_or_create_collection(
        chat_id,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )


def build_index(collection, chunks, on_progress=None):
    if collection.count() == len(chunks):
        return  # already indexed earlier

    # A different count means an unfinished earlier build: clear it and start over
    old_ids = collection.get(include=[])["ids"]  # include=[]: only fetch the ids
    if old_ids:
        collection.delete(ids=old_ids)

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]

        ids = []
        texts = []
        metadatas = []
        for n, chunk in enumerate(batch):
            ids.append(str(start + n))
            texts.append(chunk["text"])
            # Chroma metadata must be simple values, so dates are stored as text
            metadatas.append({
                "start": chunk["start"].isoformat(),
                "end": chunk["end"].isoformat(),
                "first": chunk["first"],
                "last": chunk["last"],
            })

        vectors = embed(texts, "search_document")
        collection.add(ids=ids, documents=texts, embeddings=vectors, metadatas=metadatas)
        if on_progress:
            on_progress(start + len(batch), len(chunks))


def hit_time(hit):
    return hit["start"]


def search(collection, question, k):
    # Returns up to k chunks closest in meaning to the question, oldest first
    if k < 1 or collection.count() == 0:
        return []

    question_vector = embed([question], "search_query")
    result = collection.query(query_embeddings=question_vector, n_results=min(k, collection.count()))

    hits = []
    texts = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]
    for text, meta, distance in zip(texts, metadatas, distances):
        hits.append({
            "text": text,
            "start": datetime.fromisoformat(meta["start"]),
            "end": datetime.fromisoformat(meta["end"]),
            "first": meta["first"],
            "last": meta["last"],
            "distance": distance,  # 0 = same meaning, bigger = less related
        })
    return sorted(hits, key=hit_time)

"""Persist FAISS exact cosine indexes with ordered IDs and a model identity."""

import json
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_json, resource_lock
from food_assistant.v41.inventory import digest
from food_assistant.v41.visual import normalize


def save_index(folder: Path, ids, embeddings, model_version: str):
    """Write a new index and integrity-bound ID mapping."""
    import faiss

    vectors = normalize(embeddings)
    if len(ids) != len(vectors) or len(set(ids)) != len(ids) or not model_version:
        raise ValueError("Invalid index identity")
    with resource_lock(folder):
        folder.mkdir(parents=True, exist_ok=False)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(folder / "index.faiss"))
        atomic_write_json(folder / "ids.json", ids)
        atomic_write_json(
            folder / "metadata.json",
            dict(
                model=model_version,
                dimension=vectors.shape[1],
                count=len(ids),
                files={n: digest(folder / n) for n in ("index.faiss", "ids.json")},
            ),
        )
    return folder


def load_index(folder: Path, model_version: str):
    """Reject altered bytes, IDs, model versions or geometry before retrieval."""
    import faiss

    meta = json.loads((folder / "metadata.json").read_text())
    if meta["model"] != model_version or set(meta["files"]) != {"index.faiss", "ids.json"}:
        raise ValueError("Index model or schema mismatch")
    if any(digest(folder / n) != h for n, h in meta["files"].items()):
        raise ValueError("Corrupt index")
    ids = json.loads((folder / "ids.json").read_text())
    index = faiss.read_index(str(folder / "index.faiss"))
    if index.ntotal != len(ids) or len(set(ids)) != len(ids) or index.d != meta["dimension"]:
        raise ValueError("Index geometry mismatch")
    return index, ids

import json
import os

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

EMBED_MODEL = os.environ.get("EMBED_MODEL", "ash-myth/multilingual-e5-small-ml-lecture-rag")
PASSAGE_PREFIX = os.environ.get("EMBED_PASSAGE_PREFIX", "passage: " if "e5" in EMBED_MODEL.lower() else "")
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cpu")


def build_index(use_existing_chunks_pkl: bool = False):
    print(f"Loading embedder: {EMBED_MODEL} (device={EMBED_DEVICE}, prefix={PASSAGE_PREFIX!r})")
    model = SentenceTransformer(EMBED_MODEL, device=EMBED_DEVICE)

    if use_existing_chunks_pkl and os.path.exists("chunks.pkl"):
        df = pd.read_pickle("chunks.pkl")
    else:
        records = []
        for json_file in os.listdir("jsons"):
            with open(f"jsons/{json_file}") as f:
                content = json.load(f)
            for chunk in content["chunks"]:
                records.append(
                    {
                        "chunk_id": len(records),
                        "number": chunk["number"],
                        "title": chunk["title"],
                        "start": chunk["start"],
                        "end": chunk["end"],
                        "text": chunk["text"],
                    }
                )
        df = pd.DataFrame(records)
        df.to_pickle("chunks.pkl")

    texts = [PASSAGE_PREFIX + str(t) for t in df["text"].tolist()]
    print(f"Embedding {len(texts)} chunks ...")
    embeddings = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    embeddings = embeddings.astype(np.float32)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, "faiss.index")
    print(f"{len(df)} chunks embedded into faiss.index (dim={embeddings.shape[1]})")


if __name__ == "__main__":
    build_index(use_existing_chunks_pkl=(os.environ.get("REUSE_CHUNKS_PKL", "false").lower() == "true"))

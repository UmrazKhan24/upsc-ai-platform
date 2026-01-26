import json
import os
from sentence_transformers import SentenceTransformer
import faiss
from tqdm import tqdm
import numpy as np

DATASET_PATH = "../data/datasets/class_6_social_science.json"
INDEX_DIR = "../data/indexes"
INDEX_PATH = os.path.join(INDEX_DIR, "class6_ss.faiss")
META_PATH = os.path.join(INDEX_DIR, "class6_ss_meta.json")

os.makedirs(INDEX_DIR, exist_ok=True)

print("Loading dataset...")
with open(DATASET_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

texts = [item["text"] for item in data]

print(f"Loaded {len(texts)} chunks")

print("Loading embedding model (this will use GPU if available)...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Generating embeddings...")
embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

dimension = embeddings.shape[1]
print("Embedding dimension:", dimension)

print("Building FAISS index...")
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

print("Saving index...")
faiss.write_index(index, INDEX_PATH)

print("Saving metadata...")
with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print("Index build complete.")
print("Index path:", INDEX_PATH)
print("Meta path:", META_PATH)

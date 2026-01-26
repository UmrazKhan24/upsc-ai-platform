import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_PATH = "../data/indexes/class6_ss.faiss"
META_PATH = "../data/indexes/class6_ss_meta.json"

print("Loading index...")
index = faiss.read_index(INDEX_PATH)

print("Loading metadata...")
with open(META_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def search(query, top_k=5):
    q_embedding = model.encode([query], normalize_embeddings=True)
    scores, indices = index.search(np.array(q_embedding), top_k)

    results = []
    for idx in indices[0]:
        results.append(data[idx])

    return results

print("\nNCERT Brain Ready. Ask questions (type 'exit' to quit)\n")

while True:
    query = input("Ask: ")
    if query.lower() == "exit":
        break

    results = search(query)

    print("\n--- Top NCERT Matches ---\n")
    for i, r in enumerate(results, 1):
        print(f"[{i}] Chapter file:", r["chapter_file"])
        print(r["text"][:800])
        print("\n------------------------\n")

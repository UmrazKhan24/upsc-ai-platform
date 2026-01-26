import os
import json
import faiss
import numpy as np
from pathlib import Path
from tqdm import tqdm
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import re

# ---------------- CONFIG ----------------

NCERT_ROOT = Path("../data/ncert_pdfs")
CLEAN_ROOT = Path("../data/clean_text")
CHUNK_ROOT = Path("../data/chunks")
DATASET_ROOT = Path("../data/datasets")
INDEX_ROOT = Path("../data/indexes")

CHUNK_SIZE = 350
OVERLAP = 50
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------- UTILITIES ----------------

def clean_text(text: str) -> str:
    text = re.sub(r'\n{2,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()

def chunk_text(text):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + CHUNK_SIZE
        chunks.append(" ".join(words[start:end]))
        start = end - OVERLAP
    return chunks

def read_pdf(path):
    reader = PdfReader(path)
    full = ""
    for page in reader.pages:
        t = page.extract_text()
        if t:
            full += t + "\n"
    return full

# ---------------- PIPELINE ----------------

def process_book(class_name, subject, book_dir):
    book_key = f"{class_name}_{subject}_{book_dir.name}"
    index_path = INDEX_ROOT / f"{book_key}.faiss"
    meta_path = INDEX_ROOT / f"{book_key}_meta.json"

    if index_path.exists():
        print(f"⏭️ Skipping already indexed: {book_key}")
        return

    print(f"\n📘 Processing book: {book_key}")

    all_chunks = []
    metadata = []

    for pdf in sorted(book_dir.glob("*.pdf")):
        raw = read_pdf(pdf)
        if len(raw) < 300:
            continue

        cleaned = clean_text(raw)
        chunks = chunk_text(cleaned)

        chapter_id = pdf.stem

        for i, chunk in enumerate(chunks):
            metadata.append({
                "id": f"{book_key}_{chapter_id}_{i}",
                "text": chunk,
                "class": class_name.replace("class_", ""),
                "subject": subject,
                "book": book_dir.name,
                "chapter_file": chapter_id,
                "source": "NCERT"
            })
            all_chunks.append(chunk)

    if not all_chunks:
        print("⚠️ No usable text found, skipping.")
        return

    print("🔢 Generating embeddings...")
    embedder = SentenceTransformer(EMBED_MODEL)
    embeddings = embedder.encode(
        all_chunks,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.array(embeddings))

    INDEX_ROOT.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"✅ Indexed: {book_key}")

# ---------------- RUNNER ----------------

def main():
    for class_dir in sorted(NCERT_ROOT.iterdir()):
        if not class_dir.is_dir():
            continue

        for subject_dir in sorted(class_dir.iterdir()):
            if not subject_dir.is_dir():
                continue

            for book_dir in sorted(subject_dir.iterdir()):
                if not book_dir.is_dir():
                    continue

                process_book(
                    class_dir.name,
                    subject_dir.name,
                    book_dir
                )

    print("\n🎉 ALL NCERT BOOKS INDEXED SUCCESSFULLY")

if __name__ == "__main__":
    main()

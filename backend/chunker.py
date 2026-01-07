import os
import uuid
from pathlib import Path

INPUT_DIR = Path("../data/clean_text/class_6/social_science")
OUTPUT_DIR = Path("../data/chunks/class_6/social_science")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 350  # words
OVERLAP = 50

def chunk_text(text, chunk_size=350, overlap=50):
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
        chunks.append(chunk_text)
        start = end - overlap

    return chunks

def process_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_text(text)

    chapter_id = file_path.stem

    for i, chunk in enumerate(chunks):
        chunk_file = OUTPUT_DIR / f"{chapter_id}_chunk_{i+1}.txt"
        with open(chunk_file, "w", encoding="utf-8") as out:
            out.write(chunk)

    print(f"Processed {file_path.name} → {len(chunks)} chunks")

def main():
    for file in INPUT_DIR.glob("*.txt"):
        process_file(file)

if __name__ == "__main__":
    main()

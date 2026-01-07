import json
from pathlib import Path

CHUNKS_DIR = Path("../data/chunks/class_6/social_science")
OUTPUT_FILE = Path("../data/datasets/class_6_social_science.json")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

DATASET = []

BOOK_NAME = "Exploring Society: India and Beyond"
CLASS = 6
SUBJECT = "Social Science"

def infer_tags(text: str):
    text = text.lower()
    tags = []

    if "latitude" in text or "longitude" in text:
        tags.append("geography")
    if "civilisation" in text or "harappa" in text:
        tags.append("history")
    if "government" in text or "constitution" in text:
        tags.append("polity")
    if "market" in text or "trade" in text:
        tags.append("economy")
    if "culture" in text or "tradition" in text:
        tags.append("culture")

    return tags

def build_dataset():

    for file in CHUNKS_DIR.glob("*.txt"):
        content = file.read_text(encoding="utf-8")

        item = {
            "id": f"class6_ss_{file.stem}",
            "text": content,
            "class": CLASS,
            "subject": SUBJECT,
            "book": BOOK_NAME,
            "chapter_file": file.stem.split("_chunk_")[0],
            "source": "NCERT",
            "exam": ["UPSC"],
            "papers": ["GS"],
            "level": ["prelims", "mains"],
            "tags": infer_tags(content)
        }

        DATASET.append(item)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(DATASET, f, indent=2, ensure_ascii=False)

    print(f"Dataset built: {OUTPUT_FILE}")
    print(f"Total knowledge units: {len(DATASET)}")

if __name__ == "__main__":
    build_dataset()

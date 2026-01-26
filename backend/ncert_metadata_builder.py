import os
import json
import re

PDF_DIR = "../data/ncert_pdfs/class_6/social_science"
OUTPUT_PATH = "../data/metadata/class_6_social_science.json"

CLASS = 6
SUBJECT = "Social Science"


def infer_chapter_number(filename):
    """
    Extract chapter number from filenames like:
    fees101.pdf -> 1
    fees112.pdf -> 12
    """
    match = re.search(r"fees1(\d{2})\.pdf", filename)
    if match:
        return int(match.group(1))
    return None


def build_metadata():

    metadata = {
        "class": CLASS,
        "board": "CBSE",
        "publisher": "NCERT",
        "subject": SUBJECT,
        "book_name": "Exploring Society: India and Beyond",
        "files": []
    }

    for file in sorted(os.listdir(PDF_DIR)):

        if not file.endswith(".pdf"):
            continue

        entry = {"file": file}

        # Special files
        if file.lower().endswith("gl.pdf"):
            entry["type"] = "glossary"
            entry["title"] = "Glossary"

        elif file.lower().endswith("ps.pdf"):
            entry["type"] = "prelim"
            entry["title"] = "Preliminary Pages"

        else:
            ch_no = infer_chapter_number(file)

            if ch_no is not None:
                entry["type"] = "chapter"
                entry["chapter_number"] = ch_no
                entry["title"] = f"Chapter {ch_no}"
            else:
                entry["type"] = "unknown"
                entry["title"] = "Unknown"

        metadata["files"].append(entry)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\n✅ Simple metadata built successfully.")
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    build_metadata()

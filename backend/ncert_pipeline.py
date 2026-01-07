import os
from pdf_reader import read_all_pdfs
from text_cleaner import clean_text

OUTPUT_DIR = "../data/clean_text/class_6/social_science"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def build_clean_ncert():
    chapters = read_all_pdfs()

    for chapter_name, raw_text in chapters.items():
        cleaned = clean_text(raw_text)

        output_path = os.path.join(OUTPUT_DIR, f"{chapter_name}.txt")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(cleaned)

        print(f"Saved cleaned chapter: {output_path}")

if __name__ == "__main__":
    build_clean_ncert()

import os
from pypdf import PdfReader

# Path where NCERT PDFs are stored
PDF_FOLDER = "../data/ncert_pdfs/class_6/social_science"

def read_all_pdfs():
    """
    Reads all PDF files in the given folder
    and returns a dictionary:
    {
        "fees101": "full text of chapter 1",
        "fees102": "full text of chapter 2",
        ...
    }
    """

    chapters = {}

    # Loop through every file in the folder
    for filename in os.listdir(PDF_FOLDER):

        # We only want PDF files
        if filename.endswith(".pdf"):
            file_path = os.path.join(PDF_FOLDER, filename)

            reader = PdfReader(file_path)

            full_text = ""

            # Each PDF has multiple pages
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    full_text += text + "\n"

            chapter_name = filename.replace(".pdf", "")
            chapters[chapter_name] = full_text

            print(f"Loaded {chapter_name}, length: {len(full_text)} characters")

    return chapters


if __name__ == "__main__":
    chapters_data = read_all_pdfs()

    # Print preview of one chapter
    first_key = list(chapters_data.keys())[0]
    print("\nSample Output:\n")
    print(chapters_data[first_key][:500])

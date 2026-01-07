import re

JUNK_PATTERNS = [

    # Chapter layout / InDesign artifacts
    r'chapter\d+.*?\.indd.*',

    # Reprint / publication noise
    r'Reprint\s*\d{4}[-–]\d{2}',
    r'First\s+published.*',
    r'Published\s+by\s+NCERT.*',
    r'©\s*NCERT.*',

    # Timestamps / print metadata
    r'\b\d{2}-\d{2}-\d{4}\b.*',
    r'\b\d{2}:\d{2}:\d{2}\b',

    # Book / series footers (common in NCERT)
    r'Exploring\s+Society:.*',
    r'India\s+and\s+Beyond.*',
    r'Tapestry\s+of\s+the\s+Past.*',
    r'Our\s+Cultural\s+Heritage.*',

    # Isolated scanning noise
    r'^\s*[\-_]{2,}\s*$',
]

def clean_text(text: str) -> str:
    # Remove junk patterns
    for pattern in JUNK_PATTERNS:
        text = re.sub(pattern, ' ', text, flags=re.IGNORECASE | re.MULTILINE)

    # Remove page numbers (only numbers on line)
    text = re.sub(r'\n\s*\d+\s*\n', '\n', text)

    # Remove excessive newlines
    text = re.sub(r'\n{2,}', '\n\n', text)

    # Remove extra spaces
    text = re.sub(r'[ \t]+', ' ', text)

    # Trim
    return text.strip()

import fitz  # PyMuPDF
import os

def load_resume(pdf_path: str) -> str:
    """Extract all text from resume PDF"""
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    return full_text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """Split text into overlapping chunks"""
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap  # overlap keeps context

    return chunks


def ingest_resume(pdf_path: str) -> list:
    """Main function — load + chunk resume"""
    print(f"📄 Loading resume from: {pdf_path}")

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Resume not found at {pdf_path}")

    # Step 1 — extract text
    text = load_resume(pdf_path)
    print(f"✅ Extracted {len(text)} characters from resume")

    # Step 2 — chunk it
    chunks = chunk_text(text)
    print(f"✅ Split into {len(chunks)} chunks")

    # Step 3 — preview
    print(f"\n--- First Chunk Preview ---")
    print(chunks[0])
    print(f"---------------------------\n")

    return chunks


# Quick test
if __name__ == "__main__":
    chunks = ingest_resume("data/resume.pdf")
    print(f"Total chunks ready: {len(chunks)}")
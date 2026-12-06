from pathlib import Path
from docx import Document
import argparse
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from docx.opc.exceptions import PackageNotFoundError
from zipfile import BadZipFile
import re
from embeddings import embed_document
from google.genai.errors import APIError
import psycopg
from database import save_chunks

def clean_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def extract_docx(file_path):
    if not file_path.is_file():
        print(f"File not found: {file_path}")
        raise SystemExit(1)

    document = Document(file_path)
    paragraphs_text = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            paragraphs_text.append(text)

    full_text = "\n\n".join(paragraphs_text)

    if not full_text.strip():
        print("No extractable text found in the document.")
        raise SystemExit(1)

    return full_text

def extract_pdf(file_path):
    reader = PdfReader(file_path)
    pages_text = []

    for page in reader.pages:
        text = page.extract_text() or ""
        pages_text.append(text)

    full_text = "\n\n".join(pages_text)

    return full_text

def chunk_fixed(text, chunk_size=500, overlap=100):
    step = chunk_size - overlap
    chunks = []

    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]
        chunks.append(chunk)

        if start + chunk_size >= len(text):
            break

    return chunks


def chunk_sentences(text):
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []

    for sentence in sentences:
        clean_sentence = sentence.strip()

        if clean_sentence:
            chunks.append(clean_sentence)

    return chunks

def chunk_paragraphs(text):
    paragraphs = re.split(r"\n\s*\n", text)
    chunks = []

    for paragraph in paragraphs:
        clean_paragraph = paragraph.strip()

        if clean_paragraph:
            chunks.append(clean_paragraph)

    return chunks



parser = argparse.ArgumentParser(
    description="Index a PDF or DOCX document for semantic search."
)

parser.add_argument(
    "--file",
    required=True,
    type=Path,
    help="Path to the PDF (.pdf) or Word (.docx) file to index."
)

parser.add_argument(
    "--strategy",
    required=True,
    choices=["fixed", "sentence","paragraph"],
    help="Chunking strategy."
)

args = parser.parse_args()

file_path = args.file

if not file_path.is_file():
    print(f"File not found: {file_path}")
    raise SystemExit(1)

extension = file_path.suffix.lower()

try:
    if extension == ".pdf":
        text = extract_pdf(file_path)
    elif extension == ".docx":
        text = extract_docx(file_path)
    else:
        print(f"Unsupported file type: {extension}")
        raise SystemExit(1)

except (PdfReadError, PackageNotFoundError, BadZipFile):
    print("Could not read the document. It may be damaged or invalid.")
    raise SystemExit(1)

except OSError:
    print("Could not access the document. Check file permissions.")
    raise SystemExit(1)

text = clean_text(text)

if not text.strip():
    print("No extractable text found in the document.")
    raise SystemExit(1)

if args.strategy == "fixed":
    chunks = chunk_fixed(text)
elif args.strategy == "sentence":
    chunks = chunk_sentences(text)
elif args.strategy == "paragraph":
    chunks = chunk_paragraphs(text)
    
print(f"Total chunks: {len(chunks)}")

for number, chunk in enumerate(chunks[:3], start=1):
    print(f"\n--- Chunk {number} | {len(chunk)} characters ---")
    print(chunk)



embeddings = []

print(f"\nCreating embeddings for {len(chunks)} chunks...")

try:
    for number, chunk in enumerate(chunks, start=1):
        vector = embed_document(chunk)
        embeddings.append(vector)
        print(f"Embedded chunk {number}/{len(chunks)}")

except APIError as error:
    print(f"Gemini request failed. API status: {error.code}")
    raise SystemExit(1)

except ValueError as error:
    print(f"Embedding failed: {error}")
    raise SystemExit(1)

print(f"Created {len(embeddings)} embeddings.")

try:
    saved_count = save_chunks(
        chunks,
        embeddings,
        file_path.name,
        args.strategy,
    )
except ValueError as error:
    print(f"Could not save chunks: {error}")
    raise SystemExit(1)
except psycopg.Error:
    print("Database save failed. Check Docker and database settings.")
    raise SystemExit(1)

print(f"Saved {saved_count} chunks to PostgreSQL.")

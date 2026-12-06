"""
Step 1 of the RAG pipeline: load all PDFs from data/ and confirm they read correctly.
Step 2: chunk the loaded pages into smaller overlapping pieces.
"""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from config import (
    DATA_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
)


def list_pdf_files():
    if not DATA_DIR.is_dir():
        return []
    return sorted(
        (
            path
            for path in DATA_DIR.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        ),
        key=lambda path: path.name.lower(),
    )


def load_all_documents():
    all_docs = []
    for path in list_pdf_files():
        print(f"Loading: {path.name}")
        loader = PyPDFLoader(str(path))
        docs = loader.load()
        source = (Path(DATA_DIR.name) / path.name).as_posix()
        for doc in docs:
            doc.metadata["source"] = source
        print(f"  -> {len(docs)} pages loaded")
        all_docs.extend(docs)
    return all_docs


def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    return chunks


def print_chunk_previews(chunks):
    if chunks:
        print("\n--- Preview of chunk #0 ---")
        print(chunks[0].page_content)
        print(f"\nMetadata: {chunks[0].metadata}")
    else:
        print("No text chunks are available to preview.")

    if len(chunks) > 1:
        print("\n--- Preview of chunk #1 (should overlap slightly with #0) ---")
        print(chunks[1].page_content)


if __name__ == "__main__":
    documents = load_all_documents()
    print(f"\nTotal pages loaded across all documents: {len(documents)}")

    chunks = chunk_documents(documents)
    print(f"Total chunks created: {len(chunks)}")

    print_chunk_previews(chunks)
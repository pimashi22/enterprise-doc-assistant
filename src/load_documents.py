"""
Step 1 of the RAG pipeline: load all PDFs from data/ and confirm they read correctly.
Step 2: chunk the loaded pages into smaller overlapping pieces.
"""

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

DATA_DIR = "data"


def load_all_documents():
    all_docs = []
    for filename in os.listdir(DATA_DIR):
        if filename.endswith(".pdf"):
            path = os.path.join(DATA_DIR, filename)
            print(f"Loading: {filename}")
            loader = PyPDFLoader(path)
            docs = loader.load()
            print(f"  -> {len(docs)} pages loaded")
            all_docs.extend(docs)
    return all_docs


def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    return chunks


if __name__ == "__main__":
    documents = load_all_documents()
    print(f"\nTotal pages loaded across all documents: {len(documents)}")

    chunks = chunk_documents(documents)
    print(f"Total chunks created: {len(chunks)}")

    print("\n--- Preview of chunk #0 ---")
    print(chunks[0].page_content)
    print(f"\nMetadata: {chunks[0].metadata}")

    print("\n--- Preview of chunk #1 (should overlap slightly with #0) ---")
    print(chunks[1].page_content)
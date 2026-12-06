"""
Step 3 of the RAG pipeline: embed chunks and store them in ChromaDB.
This is the step that turns plain text chunks into a searchable knowledge base.
"""
import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from config import (
    COLLECTION_NAME,
    DATA_DIR,
    EMBEDDING_MODEL,
    EXPECTED_PDF_FILENAMES,
    PERSIST_DIR,
)
from load_documents import chunk_documents, list_pdf_files, load_all_documents


def build_vectorstore(chunks):
    if not chunks:
        raise ValueError("Cannot build the vector store without document chunks.")

    print(f"Loading embedding model ({EMBEDDING_MODEL})...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    existing_vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIR),
    )
    existing_vectordb.delete_collection()

    print(f"Embedding {len(chunks)} chunks and storing in ChromaDB...")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(PERSIST_DIR),
    )
    collection_count = len(vectordb.get(include=["metadatas"])["ids"])
    print(f"Done. Vector store saved to {PERSIST_DIR}")
    print(f"Final collection count: {collection_count}")
    return vectordb


def main():
    pdf_files = list_pdf_files()
    if not pdf_files:
        expected_files = "\n".join(
            f"  - {filename}" for filename in EXPECTED_PDF_FILENAMES
        )
        raise SystemExit(
            f"No PDF files found in {DATA_DIR}.\n"
            f"Add PDFs to the {DATA_DIR.name}/ directory. Expected file names:\n"
            f"{expected_files}"
        )

    print(f"PDFs found: {len(pdf_files)}")
    documents = load_all_documents()
    chunks = chunk_documents(documents)
    print(f"Total chunks to embed: {len(chunks)}")
    if not chunks:
        raise SystemExit("PDF files were found, but no readable text chunks were extracted.")

    vectordb = build_vectorstore(chunks)

    # Quick sanity check: run one test query against the store
    print("\n--- Test retrieval: 'What was Apple's revenue?' ---")
    results = vectordb.similarity_search("What was Apple's revenue?", k=3)
    for i, doc in enumerate(results):
        print(f"\nResult {i+1} (source: {doc.metadata.get('source')}, page: {doc.metadata.get('page')}):")
        print(doc.page_content[:300])


if __name__ == "__main__":
    main()
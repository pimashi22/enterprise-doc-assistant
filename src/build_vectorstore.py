"""
Step 3 of the RAG pipeline: embed chunks and store them in ChromaDB.
This is the step that turns plain text chunks into a searchable knowledge base.
"""
import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from load_documents import load_all_documents, chunk_documents

PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "enterprise_docs"


def build_vectorstore(chunks):
    print("Loading embedding model (BAAI/bge-small-en-v1.5)... this downloads once, then caches locally.")
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    print(f"Embedding {len(chunks)} chunks and storing in ChromaDB...")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
    )
    print(f"Done. Vector store saved to ./{PERSIST_DIR}")
    return vectordb


if __name__ == "__main__":
    documents = load_all_documents()
    chunks = chunk_documents(documents)
    print(f"Total chunks to embed: {len(chunks)}")

    vectordb = build_vectorstore(chunks)

    # Quick sanity check: run one test query against the store
    print("\n--- Test retrieval: 'What was Apple's revenue?' ---")
    results = vectordb.similarity_search("What was Apple's revenue?", k=3)
    for i, doc in enumerate(results):
        print(f"\nResult {i+1} (source: {doc.metadata.get('source')}, page: {doc.metadata.get('page')}):")
        print(doc.page_content[:300])
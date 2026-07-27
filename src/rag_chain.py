"""
Step 4 of the RAG pipeline: connect retrieval to the LLM to generate real answers.
"""

import os
from dotenv import load_dotenv

load_dotenv()  # reads GROQ_API_KEY from your .env file into the environment
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA

from langchain.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain

CUSTOM_PROMPT = PromptTemplate(
    template="""You are a financial document assistant. Use ONLY the context below to answer the question.
If the answer is not contained in the context, say "I don't have information about that in these documents" — do not use outside knowledge.

Context:
{context}

Question: {question}

Answer:""",
    input_variables=["context", "question"],
)

DOCUMENT_PROMPT = PromptTemplate(
    template="[Source: {source}]\n{page_content}",
    input_variables=["page_content", "source"],
)

PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "enterprise_docs"


def get_deduplicated_retriever(vectordb, k=10, fetch_k=30):
    """Fetches fetch_k candidates, deduplicates by (source, page) metadata,
    and returns a retriever-like object yielding up to k unique chunks.
    This avoids the same page being retrieved multiple times, which wastes
    retrieval slots and can confuse the LLM with redundant near-identical text."""
    base_retriever = vectordb.as_retriever(search_kwargs={"k": fetch_k})

    from langchain_core.retrievers import BaseRetriever
    from typing import List
    from langchain_core.documents import Document
    from langchain_core.callbacks import CallbackManagerForRetrieverRun

    class DeduplicatingRetriever(BaseRetriever):
        wrapped_retriever: object
        target_k: int

        def _get_relevant_documents(
            self, query: str, *, run_manager: CallbackManagerForRetrieverRun
        ) -> List[Document]:
            candidates = self.wrapped_retriever.invoke(query)
            seen = set()
            unique_docs = []
            for doc in candidates:
                key = (doc.metadata.get("source"), doc.metadata.get("page"))
                if key not in seen:
                    seen.add(key)
                    unique_docs.append(doc)
                if len(unique_docs) >= self.target_k:
                    break
            return unique_docs

    return DeduplicatingRetriever(wrapped_retriever=base_retriever, target_k=k)


def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )
    return vectordb


def build_qa_chain(vectordb):
    retriever = get_deduplicated_retriever(vectordb, k=10, fetch_k=30)

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,  # 0 = deterministic, factual answers (not creative) - important for financial data
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": CUSTOM_PROMPT, "document_prompt": DOCUMENT_PROMPT},
    )
    return qa_chain

def build_conversational_chain(vectordb):
    """Same as build_qa_chain, but tracks conversation history so follow-up
    questions like 'what about their margins?' resolve correctly."""
    retriever = get_deduplicated_retriever(vectordb, k=10, fetch_k=30)
    

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

    conversational_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": CUSTOM_PROMPT, "document_prompt": DOCUMENT_PROMPT},
    )
    return conversational_chain


if __name__ == "__main__":
    print("Loading vector store...")
    vectordb = load_vectorstore()

    print("Building QA chain...")
    qa_chain = build_qa_chain(vectordb)

    question = "What was Apple's total revenue and how did it compare to Microsoft's?"
    print(f"\nQuestion: {question}\n")

    result = qa_chain.invoke({"query": question})

    print("--- Answer ---")
    print(result["result"])

    print("\n--- Sources used ---")
    for doc in result["source_documents"]:
        print(f"- {doc.metadata.get('source')} (page {doc.metadata.get('page')})")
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
    template="""You are a financial document assistant. Use ONLY the context
below to answer the question. If specific data relevant to the question IS
present in the context (e.g. revenue, income figures for a named company), use
it to answer directly, even if the question's phrasing is imperfect — use your
best judgment to interpret what is being asked. Only say "I don't have
information about that in these documents" if the actual topic or entity is
genuinely absent from the context, not merely because the question is
ambiguously worded.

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

CONDENSE_PROMPT = PromptTemplate(
    template="""Given the conversation history and a follow-up question, rewrite
the follow-up as a clear, well-formed standalone question. Replace pronouns
("that", "it", "they") with the actual subject from history. Do NOT embed
specific numbers or figures from the history into the rewritten question — keep
it as a general, clean question about the same topic. If the question is
already standalone, return it unchanged. Only rewrite the question, do not
answer it.

Example:
History:
Q: What was Apple's total revenue?
A: Apple's total net sales were $391,035 million.
Follow-up: How does that compare to Microsoft?
Standalone question: How does Apple's revenue compare to Microsoft's revenue?

Chat History:
{chat_history}

Follow-up question: {question}

Standalone question:""",
    input_variables=["chat_history", "question"],
)

PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "enterprise_docs"

# The stored Chroma metadata uses Windows-style relative paths, e.g.
# "data\\apple_10k_2024.pdf".
COMPANY_SOURCE_MAP = {
    "apple": "apple_10k_2024.pdf",
    "microsoft": "microsoft_10k_2024.pdf",
    "google": "google_10k_2023.pdf",
    "alphabet": "google_10k_2023.pdf",
}


def condense_question(llm, question: str, chat_history: list) -> str:
    """Rewrite a follow-up into a standalone question before retrieval."""
    if not chat_history:
        return question

    history_text = "\n".join(f"Q: {q}\nA: {a}" for q, a in chat_history)
    prompt = CONDENSE_PROMPT.format(chat_history=history_text, question=question)
    response = llm.invoke(prompt)
    return response.content.strip()


def retrieve_multi_entity(vectordb, question: str, k_per_entity: int = 6, k_default: int = 10):
    """Retrieve separately per named company when a question names two or more.

    Each company gets ``k_per_entity`` retrieval slots, so a multi-company
    comparison cannot have one filing crowd out the others. Questions naming
    fewer than two known companies retain the existing deduplicated retrieval.
    """
    question_lower = question.lower()
    mentioned = {
        filename
        for name, filename in COMPANY_SOURCE_MAP.items()
        if name in question_lower
    }

    if len(mentioned) < 2:
        return get_deduplicated_retriever(vectordb, k=k_default).invoke(question)

    all_docs = []
    for filename in sorted(mentioned):
        candidates = vectordb.similarity_search(
            question,
            k=15,
            filter={"source": {"$eq": f"data\\{filename}"}},
        )
        seen = set()
        unique_docs = []
        for doc in candidates:
            key = (doc.metadata.get("source"), doc.metadata.get("page"))
            if key not in seen:
                seen.add(key)
                unique_docs.append(doc)
            if len(unique_docs) >= k_per_entity:
                break
        all_docs.extend(unique_docs)
    return all_docs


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

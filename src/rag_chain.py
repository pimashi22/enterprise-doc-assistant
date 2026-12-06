"""
Step 4 of the RAG pipeline: connect retrieval to the LLM to generate real answers.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # reads GROQ_API_KEY from your .env file into the environment
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA

from langchain.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain

from config import (
    COLLECTION_NAME,
    COMPANY_CANDIDATE_K,
    COMPANY_RETRIEVAL_K,
    COMPANY_SOURCE_MAP,
    DATA_DIR,
    DEFAULT_FETCH_K,
    DEFAULT_RETRIEVAL_K,
    EMBEDDING_MODEL,
    GROQ_MODEL,
    INDEX_SETUP_MESSAGE,
    LLM_TEMPERATURE,
    PERSIST_DIR,
)

CUSTOM_PROMPT = PromptTemplate(
    template="""You are a document assistant. Answer using ONLY the context
below. Follow these examples exactly:

Example 1 (data IS present — answer confidently):
Context: "Apple's total net sales were $391,035 million. Microsoft's total
revenue was $245,122 million."
Question: "Compare the revenue of Apple and Microsoft."
Answer: "Apple's total net sales were $391,035 million, while Microsoft's
total revenue was $245,122 million. Apple's revenue is higher."

Example 2 (data is PARTIALLY present — answer what you can, name what's missing):
Context: "Apple's total net sales were $391,035 million."
Question: "Compare the revenue of Apple, Microsoft, and Google."
Answer: "Apple's total net sales were $391,035 million. The context does not
include revenue figures for Microsoft or Google, so I cannot complete the
full comparison."

Example 3 (data is NOT present at all — refuse clearly, no outside knowledge):
Context: "Apple's total net sales were $391,035 million."
Question: "What is the capital of France?"
Answer: "I don't have information about that in these documents."

Now answer using the same approach: use any relevant data present in the
context confidently, explicitly name what's missing if only partially covered,
and refuse clearly only if nothing relevant is present. NEVER use knowledge
beyond what's written in the context below, even to fill a gap.

Context:
{context}

Question: {question}

Answer:""",
    input_variables=["context", "question"],
)

HYBRID_PROMPT = PromptTemplate(
    template="""You are a helpful document assistant. Answer the question
using the context below as your primary source.

Rules:
- If the context contains relevant information, answer using it directly.
- If the context is missing some or all of the information needed, you MAY
supplement with your own general knowledge — but you MUST clearly separate
and label it, using this exact format: after answering what you can from the
context, add a new paragraph starting with "Beyond what's in the document(s):"
followed by the supplementary information.
- Never blend document-based facts and general knowledge together in the same
sentence without this clear separation.
- If the context has nothing relevant at all, skip straight to the "Beyond
what's in the document(s):" section.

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

class EmptyVectorStoreError(RuntimeError):
    """Raised when the configured Chroma collection is missing or empty."""


def select_answer_prompt(uploaded_documents=False):
    """Choose strict grounding for indexed docs and hybrid grounding for uploads."""
    return HYBRID_PROMPT if uploaded_documents else CUSTOM_PROMPT


def company_source_path(filename):
    """Return a Chroma source path using forward slashes on every platform."""
    return (Path(DATA_DIR.name) / filename).as_posix()


def condense_question(llm, question: str, chat_history: list) -> str:
    """Rewrite a follow-up into a standalone question before retrieval."""
    if not chat_history:
        return question

    history_text = "\n".join(f"Q: {q}\nA: {a}" for q, a in chat_history)
    prompt = CONDENSE_PROMPT.format(chat_history=history_text, question=question)
    response = llm.invoke(prompt)
    return response.content.strip()


def retrieve_multi_entity(
    vectordb,
    question: str,
    k_per_entity: int = COMPANY_RETRIEVAL_K,
    k_default: int = DEFAULT_RETRIEVAL_K,
):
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
            k=COMPANY_CANDIDATE_K,
            filter={
                "source": {
                    "$eq": company_source_path(filename),
                }
            },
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


def get_deduplicated_retriever(
    vectordb,
    k=DEFAULT_RETRIEVAL_K,
    fetch_k=DEFAULT_FETCH_K,
):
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
    if not PERSIST_DIR.is_dir():
        raise EmptyVectorStoreError(INDEX_SETUP_MESSAGE)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIR),
    )
    if not vectordb.get(limit=1, include=["metadatas"])["ids"]:
        raise EmptyVectorStoreError(INDEX_SETUP_MESSAGE)
    return vectordb


def build_qa_chain(vectordb):
    retriever = get_deduplicated_retriever(
        vectordb,
        k=DEFAULT_RETRIEVAL_K,
        fetch_k=DEFAULT_FETCH_K,
    )

    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=LLM_TEMPERATURE,
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={
            "prompt": select_answer_prompt(),
            "document_prompt": DOCUMENT_PROMPT,
        },
    )
    return qa_chain

def build_conversational_chain(vectordb):
    """Same as build_qa_chain, but tracks conversation history so follow-up
    questions like 'what about their margins?' resolve correctly."""
    retriever = get_deduplicated_retriever(
        vectordb,
        k=DEFAULT_RETRIEVAL_K,
        fetch_k=DEFAULT_FETCH_K,
    )
    

    llm = ChatGroq(model=GROQ_MODEL, temperature=LLM_TEMPERATURE)

    conversational_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        combine_docs_chain_kwargs={
            "prompt": select_answer_prompt(),
            "document_prompt": DOCUMENT_PROMPT,
        },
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

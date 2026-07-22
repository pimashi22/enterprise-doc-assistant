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

CUSTOM_PROMPT = PromptTemplate(
    template="""You are a financial document assistant. Use ONLY the context below to answer the question.
If the answer is not contained in the context, say "I don't have information about that in these documents" — do not use outside knowledge.

Context:
{context}

Question: {question}

Answer:""",
    input_variables=["context", "question"],
)

PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "enterprise_docs"


def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )
    return vectordb


def build_qa_chain(vectordb):
    retriever = vectordb.as_retriever(search_kwargs={"k": 6})

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,  # 0 = deterministic, factual answers (not creative) - important for financial data
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": CUSTOM_PROMPT},
    )
    return qa_chain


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
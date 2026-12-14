
from app.document_loader import load_document
from app.chunking import chunk_text

from app.retriever import (
    build_retriever,
    retrieve_documents
)

from app.llm import generate_answer


# STEP 1: Load document

file_path = "documents/company_policy.txt"

document = load_document(file_path)

print("Document loaded successfully!")


# STEP 2: Create chunks

chunks = chunk_text(
    text=document,
    chunk_size=100,
    chunk_overlap=20
)

print("Total chunks:", len(chunks))


# STEP 3: Build BM25 index

bm25 = build_retriever(chunks)

print("BM25 index created successfully!")


# STEP 4: Ask question

question = input("\nEnter your question: ")


# STEP 5: Retrieve relevant chunks

results = retrieve_documents(
    question=question,
    bm25=bm25,
    chunks=chunks,
    top_k=3
)


# STEP 6: Prepare context

context = "\n\n".join(
    result["chunk"]
    for result in results
)


print("\nRetrieved Context:")
print(context)


# STEP 7: Generate LLM answer

print("\nGenerating answer...")

answer = generate_answer(
    question=question,
    context=context
)


# STEP 8: Display final answer

print("\n========== FINAL ANSWER ==========")

print(answer)

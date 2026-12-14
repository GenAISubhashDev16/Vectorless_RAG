
from app.document_loader import load_document
from app.chunking import chunk_text
from app.retriever import build_retriever, retrieve_documents

document = load_document("documents/company_policy.txt")

chunks = chunk_text(
    document,
    chunk_size=100,
    chunk_overlap=20
)

print("CHUNKS:", len(chunks))

for chunk in chunks:
    print("\n", chunk)

bm25 = build_retriever(chunks)

question = "How many annual leaves do employees get?"

results = retrieve_documents(
    question,
    bm25,
    chunks,
    top_k=3
)

print("\nRETRIEVAL RESULTS:")

for result in results:
    print(result)

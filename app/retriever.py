
import re
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase words.
    Remove punctuation.
    """
    return re.findall(r"\b\w+\b", text.lower())


def build_retriever(chunks: list[str]):
    """
    Create BM25 index from document chunks.
    """

    if not chunks:
        raise ValueError("No document chunks available.")

    tokenized_docs = [
        tokenize(chunk)
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_docs)

    return bm25



def retrieve_documents(
    question: str,
    bm25,
    chunks: list[str],
    top_k: int = 3
):
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    query_tokens = tokenize(question)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    results = []

    for index, score in enumerate(scores):

        document_tokens = set(tokenize(chunks[index]))

        # Check whether at least one query word
        # matches the document chunk.
        matching_words = set(query_tokens) & document_tokens

        if matching_words:
            results.append({
                "chunk": chunks[index],
                "score": round(float(score), 4)
            })

    # Sort by BM25 relevance score
    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


# def retrieve_documents(
#     question: str,
#     bm25,
#     chunks: list[str],
#     top_k: int = 3
# ):
#     """
#     Retrieve the most relevant document chunks.
#     """

#     if not question.strip():
#         raise ValueError("Question cannot be empty.")

#     if top_k <= 0:
#         raise ValueError("top_k must be positive.")

#     query_tokens = tokenize(question)

#     if not query_tokens:
#         return []

#     scores = bm25.get_scores(query_tokens)

#     ranked_indices = sorted(
#         range(len(scores)),
#         key=lambda i: scores[i],
#         reverse=True
#     )

#     results = []

#     for index in ranked_indices[:top_k]:

#         if scores[index] > 0:

#             results.append({
#                 "chunk": chunks[index],
#                 "score": round(float(scores[index]), 4)
#             })

#     return results

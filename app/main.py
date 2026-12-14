
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.document_loader import load_document
from app.chunking import chunk_text
from app.retriever import build_retriever, retrieve_documents
from app.llm import generate_answer


# Create FastAPI application
app = FastAPI(
    title="Vectorless RAG API",
    description="Document Question Answering using BM25 and OpenAI",
    version="1.0.0"
)


# Upload directory
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# Global document index (single shared demo index)
document_chunks = []
bm25_index = None
uploaded_filename = None


# Request model
class QuestionRequest(BaseModel):
    question: str
    top_k: int = 3


# Home API
@app.get("/")
def home():
    return {
        "message": "Vectorless RAG API is running",
        "docs": "/docs"
    }


# Upload API
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    global document_chunks
    global bm25_index
    global uploaded_filename

    # Validate file extension
    extension = Path(file.filename or "").suffix.lower()

    if extension not in [".txt", ".pdf"]:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported."
        )

    try:
        # Read uploaded file
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # Save with generated filename
        filename = f"{uuid4().hex}{extension}"
        file_path = UPLOAD_DIR / filename

        file_path.write_bytes(content)

        # Load document
        document = load_document(str(file_path))

        if not document.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text found in document."
            )

        # Create chunks
        chunks = chunk_text(
            text=document,
            chunk_size=500,
            chunk_overlap=100
        )

        # Debug document and chunks
        print("\n========== DOCUMENT DEBUG ==========")
        print("Document length:", len(document))
        print("Total chunks:", len(chunks))

        for i, chunk in enumerate(chunks):
            print(f"\nChunk {i + 1}:")
            print(chunk)

        print("====================================")

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="Unable to create document chunks."
            )

        # Build BM25 index
        index = build_retriever(chunks)

        # Update active document index
        document_chunks = chunks
        bm25_index = index
        uploaded_filename = file.filename

        return {
            "message": "Document uploaded successfully",
            "filename": uploaded_filename,
            "total_characters": len(document),
            "total_chunks": len(document_chunks)
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(e)}"
        )

    finally:
        await file.close()


# Ask Question API
@app.post("/ask")
def ask_question(request: QuestionRequest):

    # Check document availability
    if bm25_index is None or not document_chunks:
        raise HTTPException(
            status_code=400,
            detail="Please upload a document first."
        )

    # Validate question
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    # Validate top_k
    if not 1 <= request.top_k <= 10:
        raise HTTPException(
            status_code=400,
            detail="top_k must be between 1 and 10."
        )

    # Retrieve relevant chunks
    results = retrieve_documents(
        question=request.question,
        bm25=bm25_index,
        chunks=document_chunks,
        top_k=request.top_k
    )

    # Handle no relevant results
    if not results:
        return {
            "question": request.question,
            "answer": "I could not find relevant information in the uploaded document.",
            "sources": []
        }

    # Prepare context
    context = "\n\n".join(
        result["chunk"]
        for result in results
    )

    # Generate LLM answer
    try:
        answer = generate_answer(
            question=request.question,
            context=context
        )

    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"LLM generation failed: {str(e)}"
        )

    return {
        "question": request.question,
        "answer": answer,
        "sources": results
    }

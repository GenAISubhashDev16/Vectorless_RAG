# 🤖 Vectorless RAG Assistant

A document-based Question Answering application built using **FastAPI, Streamlit, BM25, and OpenAI**.

This project allows users to upload PDF and TXT documents, ask questions about their content, retrieve relevant information using BM25 keyword-based retrieval, and generate answers using an OpenAI LLM.

## 🚀 Features

- Upload PDF and TXT documents.
- Extract text from uploaded documents.
- Split documents into smaller chunks.
- Perform keyword-based document retrieval using BM25.
- Generate context-aware answers using OpenAI.
- Interactive Streamlit chat interface.
- Display retrieved document sources.
- Show BM25 relevance scores.
- FastAPI REST API backend.
- Input validation and error handling.

## 🏗️ Project Architecture

```text
                 User
                  |
                  v
          Streamlit Frontend
                  |
             HTTP Requests
                  |
                  v
            FastAPI Backend
                  |
          Document Processing
                  |
          Document Loader
                  |
                  v
             Text Chunking
                  |
                  v
             BM25 Indexing
                  |
                  v
           User Question
                  |
                  v
          BM25 Retrieval
                  |
                  v
          Retrieved Context
                  |
                  v
             OpenAI LLM
                  |
                  v
          Generated Answer
                  |
                  v
          Streamlit Chat UI
```

## 📁 Project Structure

```text
vectorless_rag/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── document_loader.py
│   ├── chunking.py
│   ├── retriever.py
│   └── llm.py
│
├── frontend/
│   └── streamlit_app.py
│
├── documents/
│   └── company_policy.txt
│
├── uploads/
│
├── .env
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| FastAPI | Backend REST API |
| Streamlit | Frontend and chat interface |
| BM25 | Keyword-based information retrieval |
| OpenAI API | LLM-based answer generation |
| PyPDF | PDF text extraction |
| Pydantic | Request validation |
| Requests | Frontend-backend communication |
| Uvicorn | ASGI server |
| UV | Python dependency management |

## ⚙️ Prerequisites

Install the following:

- Python
- UV package manager
- OpenAI API key
- VS Code (recommended)

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/GenAISubhashDev16/Vectorless_RAG.git
```

### 2. Navigate to the project

```bash
cd vectorless_rag
```

### 3. Install dependencies

```bash
uv sync
```

If dependencies are not already configured, install them:

```bash
uv add fastapi uvicorn streamlit requests pypdf rank-bm25 openai python-dotenv python-multipart
```

### 4. Configure environment variables

Create a `.env` file in the root directory:

```env
OPENAI_API_KEY=your_openai_api_key
```

Replace the placeholder with your actual OpenAI API key.

**Security:** Never commit your `.env` file or expose your API key on GitHub.

## ▶️ Run the Application

The backend and frontend must run in separate terminals.

### Terminal 1: Start FastAPI Backend

```bash
uv run uvicorn app.main:app --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

FastAPI Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

### Terminal 2: Start Streamlit Frontend

```bash
uv run streamlit run frontend/streamlit_app.py
```

Frontend URL:

```text
http://localhost:8501
```

## 🔌 API Endpoints

### 1. Health Check

**Endpoint:** `GET /`

Checks whether the backend is running.

Example response:

```json
{
  "message": "Vectorless RAG API is running",
  "docs": "/docs"
}
```

### 2. Upload Document

**Endpoint:** `POST /upload`

Uploads and processes PDF or TXT documents.

Processing steps:

1. Validate the uploaded file.
2. Extract document text.
3. Split text into chunks.
4. Build a BM25 retrieval index.
5. Store the active document index in memory.

Example response:

```json
{
  "message": "Document uploaded successfully",
  "filename": "company_policy.txt",
  "total_characters": 350,
  "total_chunks": 1
}
```

### 3. Ask Question

**Endpoint:** `POST /ask`

Retrieves relevant document chunks and generates an answer.

Request:

```json
{
  "question": "How many annual leaves do employees get?",
  "top_k": 3
}
```

Example response:

```json
{
  "question": "How many annual leaves do employees get?",
  "answer": "Employees receive 20 days of annual leave every year.",
  "sources": [
    {
      "chunk": "Employees receive 20 days of annual leave every year.",
      "score": -1.1248
    }
  ]
}
```

*The example BM25 score is illustrative; actual scores depend on the document and retrieval corpus.*

## 🧠 How Vectorless RAG Works

Unlike traditional vector-based RAG systems, this project uses BM25 for document retrieval.

### Step 1: Document Loading

Extracts text from PDF and TXT files.

### Step 2: Text Chunking

Divides extracted text into smaller sections.

Current configuration:

- Chunk size: 500 characters
- Chunk overlap: 100 characters

### Step 3: BM25 Indexing

Builds a keyword-based search index using `rank-bm25`.

### Step 4: Retrieval

Matches question tokens against document chunks and selects relevant results.

### Step 5: LLM Generation

Passes the retrieved context and user question to OpenAI.

The LLM generates an answer based on the provided context.

## 🧪 Example Questions

Using the sample `company_policy.txt` document:

| Question | Expected Answer |
|---|---|
| How many annual leaves do employees get? | 20 days |
| What are the working hours? | 9 AM to 6 PM |
| When is salary paid? | Last working day of every month |
| How many remote working days are allowed? | 2 days per week |

## 🔐 Environment and Security

- Keep API keys in environment variables.
- Do not upload confidential documents to an untrusted environment.
- Add file size and content validation before production deployment.
- Add authentication and authorization before exposing APIs publicly.
- Configure appropriate CORS policies if the frontend and backend are hosted on different origins.

## ⚠️ Current Limitations

- Supports PDF and TXT documents.
- Uses BM25 keyword-based retrieval.
- Maintains one active document index in memory.
- Uploading another document replaces the previous active index.
- Server restart clears the in-memory retrieval index.
- No persistent conversation history.
- No multi-user document isolation yet.
- No RAGAS evaluation integration yet.

## 🔮 Future Enhancements

- Multiple document support.
- Persistent document storage.
- Conversation history.
- User authentication.
- Hybrid search (BM25 + Vector Search).
- Semantic retrieval.
- RAGAS evaluation.
- Docker deployment.
- AWS deployment.
- Multi-user document management.

## 👨‍💻 Author

**GenAI / Agentic AI Developer**

Technologies: Python, FastAPI, Streamlit, RAG, BM25, OpenAI, LangChain, LangGraph.

---

⭐ If you find this project useful, consider giving the repository a star on GitHub.

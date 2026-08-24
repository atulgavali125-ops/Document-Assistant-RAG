# 📚 Local PDF RAG Assistant

A scalable retrieval-augmented generation (RAG) system built with **FastAPI**, **Streamlit**, **LangChain**, **FAISS**, **Redis**, and **Groq LLM**. 

It allows users to upload PDF documents, build local vector indexes, and ask contextual questions via a real-time conversational chat interface with session history.

---

## 🏗 System Architecture

* **Frontend UI**: Built with Streamlit for dynamic session management and chat rendering.
* **Backend API**: Powered by FastAPI and Uvicorn.
* **Vector Store**: Local FAISS vector index using HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`) embeddings.
* **LLM Engine**: Groq API (`openai/gpt-oss-120b` for RAG responses & `openai/gpt-oss-20b` for JSON intent parsing).
* **Memory & Storage**: Redis for chat history state management and local PDF ingestion pipelines.

---

## 📁 Project Structure

```text
PDF_RAG/
├── app.py              # FastAPI server & route handlers
├── backend.py          # Core RAG logic, intent routing, and Redis memory
├── doc_ingestion.py    # Document loading, splitting, embedding, & FAISS indexing
├── frontend.py         # Streamlit UI interface
├── config.py           # Configuration parameters and environment variables
├── requirements.txt    # Project dependencies
├── .env                # Secret keys (GROQ_API_KEY, REDIS_HOST, etc.)
└── storage/            # PDF uploads & persisted FAISS vector indexes

## 🚀 Getting Started

### 1. Prerequisites

* Python 3.10+ (Recommended Python 3.11 - 3.13)
* Docker (for running Redis) or a local Redis installation
* Groq API Key ([Get one at Groq Console](https://console.groq.com/))

### 2. Environment Setup

Clone the repository and set up a Python virtual environment:

```bash
# Activate virtual environment (Windows PowerShell)
.\myenv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

```

Create a `.env` file in the root directory:

```env
GROQ_API_KEY="your-groq-api-key-here"
REDIS_HOST="localhost"
REDIS_PORT=6379

```

---

## 🏃 Running the Application

### Step 1: Start Redis Database

Run Redis using Docker (recommended):

```bash
docker run -d --name redis-rag -p 6379:6379 redis/redis-stack:latest

```

### Step 2: Ingest PDF Documents (Initial Setup)

Run document ingestion to parse PDFs in `./storage/pdfs` and generate the local FAISS index:

```bash
python doc_ingestion.py

```

### Step 3: Launch FastAPI Backend

Start the REST API server on port **8000**:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

```

> API Swagger Documentation is available at: `http://localhost:8000/docs`

### Step 4: Launch Streamlit Frontend

In a new terminal window, start the Streamlit UI on port **8501**:

```bash
streamlit run frontend.py --server.port 8501 --server.runOnSave true

```

> Open `http://localhost:8501` in your browser to interact with the assistant.

---

## 🛠 Features

* [x] **Context-Aware Intent Classification**: Classifies user inputs into `GREETING`, `GENERAL`, or `PDF_QUERY`.
* [x] **Query Rephrasing**: Dynamically rewrites conversational questions into standalone search queries using past chat context.
* [x] **Redis Session Memory**: Persists conversation history per user session ID.
* [x] **Local Embedding Generation**: Fast, offline vector embeddings using HuggingFace.
* [x] **Strict Context Guardrails**: System prompts prevent model hallucination by enforcing responses strictly derived from PDF content.

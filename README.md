# Multi-Tenant Brand Q&A Agent

An AI-powered, multi-tenant Question Answering system built using Python, FastAPI, LangChain, LangGraph, Google Gemini, and ChromaDB. The application allows multiple tenants (brands) to ingest their own documents and ask questions based on their respective knowledge bases using Retrieval-Augmented Generation (RAG).

## 🚀 Project Overview

The Multi-Tenant Brand Q&A Agent is designed to provide accurate, context-aware answers from brand-specific documents while maintaining strict tenant-level data isolation.

Each tenant can upload or ingest documents, which are processed, chunked, converted into vector embeddings, and stored in ChromaDB. When a user asks a question, the system retrieves relevant document chunks and uses Google Gemini to generate an answer grounded in the retrieved context.

The application uses an agent-based workflow to manage question processing, retrieval, and response generation.

## ✨ Key Features

- **Multi-Tenant Architecture:** Supports multiple brands with isolated knowledge bases.
- **Document Ingestion:** Ingests and processes brand-specific web content.
- **RAG Pipeline:** Implements Retrieval-Augmented Generation for context-aware responses.
- **AI Agent Workflow:** Uses LangGraph to orchestrate retrieval and answer-generation workflows.
- **Vector Search:** Uses ChromaDB for storing and retrieving document embeddings.
- **Tenant Data Isolation:** Ensures one tenant cannot retrieve another tenant's documents.
- **Duplicate Detection:** Prevents duplicate document ingestion.
- **REST API:** Exposes endpoints through FastAPI.
- **API Documentation:** Interactive Swagger UI for testing endpoints.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| FastAPI | REST API development |
| LangChain | LLM and retrieval integration |
| LangGraph | Agent workflow orchestration |
| Google Gemini | LLM and embedding generation |
| ChromaDB | Vector database |
| Pydantic | Request validation and data schemas |
| Pytest | Automated testing |
| Uvicorn | ASGI application server |

## 🏗️ Architecture

The application follows a modular architecture:

1. **API Layer:** Handles incoming requests and responses using FastAPI.
2. **Ingestion Service:** Extracts and processes document content.
3. **Chunking:** Splits documents into smaller chunks for efficient retrieval.
4. **Embedding Generation:** Converts document chunks into vector embeddings using Google Gemini.
5. **Vector Storage:** Stores embeddings in ChromaDB with tenant-specific metadata.
6. **Retrieval Service:** Retrieves relevant document chunks based on user queries and tenant identity.
7. **Agent Workflow:** Uses LangGraph to coordinate retrieval and answer generation.
8. **LLM Response:** Generates answers using Google Gemini based on retrieved context.

## 📁 Project Structure

```text
Brand_QA_Agent/
│
├── app/
│   ├── main.py
│   ├── api/
│   │   └── routes.py
│   ├── schemas/
│   │   ├── ingest.py
│   │   └── ask.py
│   ├── services/
│   │   ├── ingestion.py
│   │   ├── retrieval.py
│   │   └── llm.py
│   ├── agent/
│   │   ├── state.py
│   │   ├── nodes.py
│   │   └── graph.py
│   ├── vectorstore/
│   │   └── chroma.py
│   └── core/
│       └── config.py
│
├── tests/
│   ├── test_tenant_isolation.py
│   └── test_agent_decision.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

*Note: Adjust the structure above to match the actual files in your repository.*

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/vaibhavbn7/Multi-Tenant-Brand-Q-A-Agent.git

cd Multi-Tenant-Brand-Q-A-Agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a template.

```env
GOOGLE_API_KEY=your_google_api_key
```

Never commit your actual API key.

### 5. Run the application

```bash
uvicorn app.main:app --reload
```

The application will be available at:

- API Base URL: http://127.0.0.1:8000
- Swagger Documentation: http://127.0.0.1:8000/docs
- Health Check: http://127.0.0.1:8000/health

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/tenants/{tenant_id}/ingest` | Ingest brand-specific documents |
| POST | `/tenants/{tenant_id}/ask` | Ask questions against tenant documents |
| GET | `/health` | Application health check |

Refer to Swagger UI (`/docs`) for request schemas and response examples.

## 🧪 Testing

Run the automated test suite:

```bash
pytest -v
```

Key test scenarios:

- Tenant-level document isolation.
- Duplicate document ingestion handling.
- Agent decision and retrieval workflow.
- Prevention of cross-tenant information retrieval.

## 🎯 Example Use Case

Consider two independent tenants:

- **Tenant 1:** Nike
- **Tenant 2:** Apple

Tenant 1 ingests Nike-related content, while Tenant 2 ingests Apple-related content.

When Tenant 1 asks a question about Nike, the system retrieves information only from Tenant 1's knowledge base.

If Tenant 2 attempts to access Nike-specific information, the system does not expose Tenant 1's documents.

This demonstrates tenant-level data isolation within the RAG pipeline.

## 🔮 Future Enhancements

- Authentication and role-based access control.
- Support for PDF and additional document formats.
- Production-ready persistent vector storage.
- Docker-based deployment.
- Cloud deployment and monitoring.
- Advanced evaluation of RAG response quality.

## 👨‍💻 Author

**Vaibhav B N**

Python Backend Developer | Generative AI Engineer

[GitHub](https://github.com/vaibhavbn7)

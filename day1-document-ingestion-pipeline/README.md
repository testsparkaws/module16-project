# Enterprise Document Intelligence System

## Day 1: Document Ingestion Pipeline

### Architecture
```
Upload → Parse → Chunk → Embed → Index (Vector DB)
```

### Tech Stack
- **Backend**: FastAPI (async), Python 3.11+
- **Parsing**: pdfplumber (PDF), python-docx (DOCX), Unstructured (fallback)
- **Chunking**: LangChain RecursiveCharacterTextSplitter
- **Embeddings**: OpenAI text-embedding-3-small
- **Vector DB**: Pinecone (cloud) / pgvector (self-hosted)
- **Storage**: AWS S3 / MinIO (local dev)
- **Queue**: Celery + Redis (Day 2)
- **DB**: PostgreSQL (metadata)
- **Frontend**: React 18 + TypeScript + Tailwind

### Quick Start
```bash
cp .env.example .env
docker-compose up -d
pip install -r requirements.txt
uvicorn app.main:app --reload
cd frontend && npm install && npm run dev
```

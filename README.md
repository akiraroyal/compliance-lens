# Compliance Lens

Hybrid RAG document intelligence system for financial compliance, risk, and regulatory policy documents.

Compliance Lens is an AI-powered document assistant that allows users to upload compliance PDFs or text files, retrieve relevant sections with hybrid search, and generate grounded answers using Azure OpenAI. The system is designed for finance and regulatory use cases such as KYC review, policy lookup, risk procedures, and compliance analysis.

This project is containerized with Docker and built to be deployed to AWS.

---

## What It Does

Compliance Lens helps users:

- upload financial compliance or risk documents
- search long policy manuals using natural language
- retrieve relevant sections with hybrid retrieval
- generate answers grounded in the uploaded document
- surface section and page-based citations
- support enterprise-style document intelligence workflows

Example questions:

- What is the CAMELS rating system?
- What responsibilities do FDIC examiners have during an examination?
- What role does capital adequacy play in bank supervision?
- What are the required risk management procedures in this document?

---

## Key Features

- **Hybrid RAG pipeline**
  - keyword retrieval
  - semantic vector retrieval
  - Reciprocal Rank Fusion (RRF)
  - cross-encoder reranking

- **Grounded generation**
  - uses Azure OpenAI for query expansion and answer generation
  - answers are based on retrieved document evidence
  - avoids unsupported claims when evidence is missing

- **Finance/compliance use cases**
  - compliance lookup
  - policy retrieval
  - risk procedures
  - supervisory and regulatory documents

- **AWS-ready deployment**
  - Dockerized application
  - designed for container deployment to AWS

---

## Architecture

### Retrieval Pipeline

User Query  
→ Query Expansion  
→ Keyword Search  
→ Semantic Vector Search  
→ Reciprocal Rank Fusion (RRF)  
→ Cross-Encoder Re-Ranking  
→ Top Evidence Chunks  
→ Azure OpenAI Answer Generation

### Components

- **Frontend:** HTML, CSS, JavaScript
- **Backend:** FastAPI
- **LLM:** Azure OpenAI
- **Embeddings:** Azure OpenAI embedding model
- **Vector Store:** ChromaDB
- **Reranker:** Sentence Transformers CrossEncoder
- **Containerization:** Docker
- **Deployment Target:** AWS




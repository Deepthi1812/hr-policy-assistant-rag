# HR Policy Assistant (RAG-Based Chatbot)

## Overview

HR Policy Assistant is a Retrieval-Augmented Generation (RAG) chatbot that helps employees quickly find answers from HR policy documents.

The assistant:

- Loads HR policy PDF documents
- Creates embeddings from document content
- Stores embeddings in FAISS
- Retrieves relevant information using semantic search
- Generates grounded responses using Google Gemini
- Provides source citations

---

## Features

- PDF Document Processing
- Semantic Search using FAISS
- Conversational Chat Interface
- Source Attribution
- Session Chat History
- Suggested Questions
- Prompt Injection Protection
- Hallucination Prevention

---

## Tech Stack

### Frontend
- Streamlit

### Backend
- Python

### Vector Database
- FAISS

### Embedding Model
- Sentence Transformers (all-MiniLM-L6-v2)

### LLM
- Google Gemini 1.5 Flash

---

## Project Structure

hr-assistant/
├── app.py
├── chatbot.py
├── ingest.py
├── data/
├── utils/
├── vectorstore/
└── requirements.txt

---

## Installation

```bash
pip install -r requirements.txt



## Suggested Questions

Users can try asking:

- What is the leave policy?
- What are the reimbursement guidelines?
- What employee benefits are available?
- How many annual leaves are employees entitled to?
- What is the work-from-home policy?
- What is the travel reimbursement process?
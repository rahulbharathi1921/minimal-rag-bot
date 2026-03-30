# Minimal RAG Bot

A simple Retrieval-Augmented Generation (RAG) chatbot using LangChain, Ollama, and FAISS.

## Features
- Ingest PDF documents from the `data/` folder.
- Store embeddings in a local FAISS vector store.
- Chat with your documents using `llama3.2:3b`.

## Requirements
- Python 3.10+
- [Ollama](https://ollama.com/) (installed and running)
- Ollama Models:
  - `nomic-embed-text:v1.5`
  - `llama3.2:3b`

## Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/minimal-rag-bot.git
   cd minimal-rag-bot
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   # On Windows
   .\venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Ingest documents**:
   Place your PDF files in the `data/` folder and run:
   ```bash
   python ingest.py
   ```

2. **Chat**:
   ```bash
   python chat.py
   ```

## Project Structure
- `ingest.py`: Script to process PDFs and create embeddings.
- `chat.py`: Main chat interface.
- `data/`: Folder for source PDF files.
- `vector_store/`: Local database for embeddings (ignored by Git).
- `requirements.txt`: Python package list.

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

import os

def ingest_pdf():
    data_folder = "data"
    if not os.path.exists(data_folder):
        os.makedirs(data_folder)
        print(f"Created {data_folder} folder. Please put PDF files there.")
        return

    pdf_files = [f for f in os.listdir(data_folder) if f.lower().endswith('.pdf')]
    
    if not pdf_files:
        print("No PDF files found in 'data/' directory.")
        return

    all_chunks = []
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )

    for pdf_file in pdf_files:
        pdf_path = os.path.join(data_folder, pdf_file)
        print(f"Processing {pdf_file}...")
        
        try:
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()
            chunks = text_splitter.split_documents(docs)
            chunks = [c for c in chunks if c.page_content.strip()]
            all_chunks.extend(chunks)
            print(f"  - Extracted {len(chunks)} chunks from {pdf_file}")
        except Exception as e:
            print(f"  - Error reading {pdf_file}: {e}")

    if not all_chunks:
        print("No text extracted from any PDF.")
        return

    embeddings = OllamaEmbeddings(model="nomic-embed-text:v1.5")
    db = FAISS.from_documents(all_chunks, embeddings)
    db.save_local("vector_store")

    print(f"✅ Successfully ingested total {len(all_chunks)} chunks from {len(pdf_files)} files into 'vector_store'.")

if __name__ == "__main__":
    ingest_pdf()

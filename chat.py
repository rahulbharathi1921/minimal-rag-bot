from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM, OllamaEmbeddings

embeddings = OllamaEmbeddings(model="nomic-embed-text:v1.5")
db = FAISS.load_local("vector_store", embeddings, allow_dangerous_deserialization=True)

llm = OllamaLLM(
    model="llama3.2:3b",
    temperature=0.0,
)

while True:
    query = input("\nAsk: ")
    if query.lower() in ["exit", "quit"]:
        break

    print(f"\nSearching for: {query}")
    try:
        docs = db.similarity_search(query, k=6)
        print(f"Found {len(docs)} documents.")
        
        # Debug: Print the content of retrieved docs to see what's being fed to the LLM
        print("\n--- RETRIEVED CONTEXT START ---")
        for i, doc in enumerate(docs):
            print(f"\n[Doc {i+1}]: {doc.page_content[:200]}...") # Print first 200 chars
        print("\n--- RETRIEVED CONTEXT END ---\n")

        context = "\n\n".join(d.page_content for d in docs)

        prompt = f"""
Answer the question based on the Context below.
The Context contains extracts from a document.
If the answer is explicitly found in the context, provide it.
If the Context seems relevant but doesn't contain the exact answer, summarize what is present.
If the Context is completely unrelated, say "Not found in document".

Context:
{context}

Question:
{query}
"""
        print("Invoking LLM...")
        response = llm.invoke(prompt)
        print("\nmaxAnswer:", response)
    
    except Exception as e:
        print(f"\nError occurred: {e}")

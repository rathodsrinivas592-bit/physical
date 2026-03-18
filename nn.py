import faiss
import numpy as np
import ollama
import pickle

# ---------------------------
# Load Index + Data
# ---------------------------
index = faiss.read_index("health.index")

with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

# ---------------------------
# Get Embedding
# ---------------------------
def get_embedding(text):
    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )
    return np.array(response["embedding"], dtype="float32")

# ---------------------------
# Ask Function
# ---------------------------
def ask(query):
    query_vec = get_embedding(query)

    D, I = index.search(np.array([query_vec]), k=3)

    results = [chunks[i] for i in I[0]]
    context = "\n".join(results)

    prompt = f"""
You are a physical health expert.

Context:
{context}

Question:
{query}
"""

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\nAnswer:\n", response["message"]["content"])

# ---------------------------
# Run Loop
# ---------------------------
if __name__ == "__main__":
    while True:
        q = input("\nAsk: ")

        if q.lower() == "exit":
            break

        ask(q)           
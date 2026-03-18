import faiss
import numpy as np
import ollama
import pickle

# ---------------------------
# Load Data
# ---------------------------
def load_data(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    return [line.strip() for line in lines if line.strip()]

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
# Build FAISS Index
# ---------------------------
def build_index(chunks):
    embeddings = [get_embedding(chunk) for chunk in chunks]

    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)

    index.add(np.array(embeddings))

    return index, embeddings

# ---------------------------
# Run
# ---------------------------
if __name__ == "__main__":
    chunks = load_data("data.txt")
    print(f"Loaded {len(chunks)} chunks")

    index, embeddings = build_index(chunks)

    # ✅ Save FAISS index
    faiss.write_index(index, "health.index")

    # ✅ Save chunks mapping
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print("✅ FAISS index saved as health.index")
    
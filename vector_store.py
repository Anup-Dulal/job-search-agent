import chromadb
from sentence_transformers import SentenceTransformer
import os

# Load embedding model once (runs locally, no API needed)
print("⏳ Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ Embedding model loaded!")

# Initialize ChromaDB (local, saves to disk)
client = chromadb.PersistentClient(path="./chroma_db")


def get_or_create_collection(name: str):
    """Get existing collection or create new one"""
    return client.get_or_create_collection(name=name)


def store_chunks(chunks: list, collection_name: str, metadata_list: list = None):
    """Embed chunks and store in ChromaDB"""
    collection = get_or_create_collection(collection_name)

    print(f"⏳ Embedding {len(chunks)} chunks...")
    embeddings = embedding_model.encode(chunks).tolist()

    # Create IDs for each chunk
    ids = [f"{collection_name}_chunk_{i}" for i in range(len(chunks))]

    # Default metadata if none provided
    if metadata_list is None:
        metadata_list = [{"source": collection_name} for _ in chunks]

    # Store in ChromaDB
    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadata_list
    )

    print(f"✅ Stored {len(chunks)} chunks in collection: '{collection_name}'")


def retrieve(query: str, collection_name: str, top_k: int = 5) -> list:
    """Find most relevant chunks for a query"""
    collection = get_or_create_collection(collection_name)

    # Embed the query
    query_embedding = embedding_model.encode([query]).tolist()

    # Search ChromaDB
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    # Return documents and metadata together
    docs = results["documents"][0]
    metas = results["metadatas"][0]

    return [{"text": doc, "metadata": meta} for doc, meta in zip(docs, metas)]


def store_jobs(jobs: list):
    """Embed job listings and store in ChromaDB"""
    collection = get_or_create_collection("jobs")

    print(f"⏳ Embedding {len(jobs)} job listings...")

    documents = []
    metadatas = []
    ids = []

    for i, job in enumerate(jobs):
        doc_text = f"""
        Title: {job['title']}
        Company: {job['company']}
        Location: {job['location']}
        Salary: {job['salary']}
        Description: {job['description'][:500]}
        Source: {job['source']}
        """
        documents.append(doc_text)
        metadatas.append({
            "title": str(job.get("title", "N/A")),
            "company": str(job.get("company", "N/A")),
            "location": str(job.get("location", "N/A")),
            "salary": str(job.get("salary", "N/A")),
            "url": str(job.get("url", "N/A")),
            "source": str(job.get("source", "N/A"))
        })
        ids.append(f"job_{i}")

    embeddings = embedding_model.encode(documents).tolist()

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"✅ Stored {len(jobs)} jobs in ChromaDB!")


# Quick test
if __name__ == "__main__":
    from resume_ingestor import ingest_resume

    # Step 1 — ingest resume
    chunks = ingest_resume("data/resume.pdf")

    # Step 2 — store in ChromaDB
    store_chunks(chunks, collection_name="resume")

    # Step 3 — test retrieval
    print("\n🔍 Testing retrieval...")
    query = "What are the main skills and experience?"
    results = retrieve(query, collection_name="resume", top_k=3)

    print(f"\nQuery: '{query}'")
    print(f"Top {len(results)} matches:\n")
    for i, result in enumerate(results):
        print(f"--- Match {i+1} ---")
        print(result["text"][:300])
        print()
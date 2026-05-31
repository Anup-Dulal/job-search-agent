import os
from dotenv import load_dotenv
from resume_ingestor import ingest_resume
from vector_store import store_chunks, store_jobs, retrieve
from job_fetcher import fetch_all_jobs
from agent import run_agent

load_dotenv()

def main():
    print("\n" + "="*60)
    print("🚀 JOB SEARCH RAG AGENT")
    print("="*60)

    # ── Step 1: Ingest Resume ────────────────────────────────
    print("\n📄 STEP 1: Loading your resume...")
    chunks = ingest_resume("data/resume.pdf")
    store_chunks(chunks, collection_name="resume")
    print("✅ Resume ingested & stored!")

    # ── Step 2: Fetch Jobs ───────────────────────────────────
    print("\n🔍 STEP 2: Fetching real job listings...")
    role = input("\nWhat role are you looking for? (e.g. Java Backend Developer): ").strip()
    location = input("Which location? (e.g. India, Bangalore): ").strip()
    max_jobs = int(input("How many jobs to fetch per platform? (e.g. 10): ").strip())

    jobs = fetch_all_jobs(role=role, location=location, max_jobs=max_jobs)

    # ── Step 3: Store Jobs ───────────────────────────────────
    print("\n💾 STEP 3: Storing jobs in ChromaDB...")
    store_jobs(jobs)
    print("✅ Jobs stored!")

    # ── Step 4: Run Agent ────────────────────────────────────
    print("\n🤖 STEP 4: Running AI agent...")
    query = f"Find me the best {role} jobs in {location} based on my resume. Rank them by fit."
    run_agent(query)

    print("\n✅ Done! Apply to your best matches above.")
    print("="*60)


if __name__ == "__main__":
    main()
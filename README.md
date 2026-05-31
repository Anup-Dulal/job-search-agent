# Job Search RAG Agent

An AI-powered job search pipeline that matches your resume to real job listings using RAG + LLM Agent.

## What it does
- Fetches real jobs from LinkedIn and Naukri via Apify
- Embeds your resume and job listings into ChromaDB
- Uses Groq LLM agent to rank jobs by match score
- Identifies skill gaps and provides direct apply URLs

## Stack
- Embeddings: sentence-transformers (all-MiniLM-L6-v2)
- Vector DB: ChromaDB
- Job Data: Apify (LinkedIn + Naukri scrapers)
- LLM Agent: Groq (llama-3.3-70b-versatile)

## Setup
1. Clone the repo
2. Install dependencies:
pip install sentence-transformers chromadb pymupdf requests python-dotenv openai

3. Create .env file:
GROQ_API_KEY=your_groq_key
APIFY_TOKEN=your_apify_token

4. Add your resume PDF to data/resume.pdf

5. Run:
python3 main.py

## Project Structure
- resume_ingestor.py — parses and chunks resume
- vector_store.py — embeds and stores in ChromaDB
- job_fetcher.py — fetches jobs from LinkedIn + Naukri
- agent.py — Groq LLM agent with tool use
- main.py — runs the full pipeline

import requests
import os
import time
from dotenv import load_dotenv

load_dotenv()

APIFY_TOKEN = os.getenv("APIFY_TOKEN")

ACTORS = {
    "linkedin": "curious_coder/linkedin-jobs-scraper",
    "naukri": "muhammetakkurtt/naukri-job-scraper"
}


def run_actor(actor_id: str, input_data: dict) -> list:
    """Run an Apify actor and wait for results"""

    # Step 1 — Start the actor run
    print(f"🚀 Starting Apify actor: {actor_id}")
    actor_slug = actor_id.replace("/", "~")
    run_url = f"https://api.apify.com/v2/acts/{actor_slug}/runs?token={APIFY_TOKEN}"

    response = requests.post(run_url, json=input_data)

    if response.status_code != 201:
        print(f"❌ Failed to start actor: {response.text}")
        return []

    run_id = response.json()["data"]["id"]
    dataset_id = response.json()["data"]["defaultDatasetId"]
    print(f"✅ Actor started! Run ID: {run_id}")

    # Step 2 — Wait for actor to finish
    print(f"⏳ Waiting for results...")
    status_url = f"https://api.apify.com/v2/actor-runs/{run_id}?token={APIFY_TOKEN}"

    while True:
        status_response = requests.get(status_url)
        status = status_response.json()["data"]["status"]
        print(f"   Status: {status}")

        if status == "SUCCEEDED":
            break
        elif status in ["FAILED", "ABORTED", "TIMED-OUT"]:
            print(f"❌ Actor failed with status: {status}")
            return []

        time.sleep(5)  # wait 5 seconds before checking again

    # Step 3 — Fetch results
    print(f"📥 Fetching results...")
    dataset_url = f"https://api.apify.com/v2/datasets/{dataset_id}/items?token={APIFY_TOKEN}"
    results = requests.get(dataset_url).json()
    print(f"✅ Got {len(results)} jobs!")

    return results


def fetch_linkedin_jobs(role: str, location: str, max_jobs: int = 10) -> list:
    """Fetch jobs from LinkedIn via Apify"""
    print(f"\n🔍 Fetching LinkedIn jobs for: {role} in {location}")

    # Build LinkedIn search URL directly
    role_encoded = role.replace(" ", "%20")
    location_encoded = location.replace(" ", "%20")
    linkedin_url = f"https://www.linkedin.com/jobs/search/?keywords={role_encoded}&location={location_encoded}"

    input_data = {
        "urls": [linkedin_url],
        "maxResults": max_jobs
    }

    raw_jobs = run_actor(ACTORS["linkedin"], input_data)

    # Clean and normalize
    jobs = []
    for job in raw_jobs:
        jobs.append({
            "title": job.get("title", "N/A"),
            "company": job.get("companyName", job.get("company", "N/A")),
            "location": job.get("location", "N/A"),
            "description": job.get("description", job.get("jobDescription", "N/A")),
            "url": job.get("jobUrl", job.get("url", "N/A")),
            "salary": job.get("salary", "Not mentioned"),
            "source": "LinkedIn"
        })

    return jobs


def fetch_naukri_jobs(role: str, location: str, max_jobs: int = 10) -> list:
    """Fetch jobs from Naukri via Apify"""
    print(f"\n🔍 Fetching Naukri jobs for: {role} in {location}")

    input_data = {
        "keyword": role,
        "location": location,
        "count": max_jobs
    }

    raw_jobs = run_actor(ACTORS["naukri"], input_data)

    # Clean and normalize
    jobs = []
    for job in raw_jobs:
        jobs.append({
            "title": job.get("title", "N/A"),
            "company": job.get("company", "N/A"),
            "location": job.get("location", "N/A"),
            "description": job.get("jobDescription", "N/A"),
            "url": job.get("jdURL", "N/A"),
            "salary": job.get("salary", "Not mentioned"),
            "source": "Naukri"
        })

    return jobs


def fetch_all_jobs(role: str, location: str, max_jobs: int = 10) -> list:
    """Fetch from both LinkedIn and Naukri and merge"""
    linkedin_jobs = fetch_linkedin_jobs(role, location, max_jobs)
    naukri_jobs = fetch_naukri_jobs(role, location, max_jobs)

    all_jobs = linkedin_jobs + naukri_jobs
    print(f"\n✅ Total jobs fetched: {len(all_jobs)} ({len(linkedin_jobs)} LinkedIn + {len(naukri_jobs)} Naukri)")

    return all_jobs


# Quick test
if __name__ == "__main__":
    jobs = fetch_all_jobs(
        role="Java Backend Developer",
        location="India",
        max_jobs=5
    )

    print(f"\n--- Sample Job ---")
    if jobs:
        job = jobs[0]
        print(f"Title:    {job['title']}")
        print(f"Company:  {job['company']}")
        print(f"Location: {job['location']}")
        print(f"Source:   {job['source']}")
        print(f"URL:      {job['url']}")
        print(f"Salary:   {job['salary']}")
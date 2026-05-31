import os
import json
from openai import OpenAI
from dotenv import load_dotenv
from vector_store import retrieve

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# ── Tools the agent can use ──────────────────────────────────────────

def search_jobs(query: str, top_k: int = 5) -> str:
    """RAG: search job listings by query"""
    results = retrieve(query, collection_name="jobs", top_k=top_k)
    if not results:
        return "No jobs found."

    output = ""
    for i, r in enumerate(results):
        m = r["metadata"]
        output += f"""
Job {i+1}:
  Title:    {m.get('title')}
  Company:  {m.get('company')}
  Location: {m.get('location')}
  Salary:   {m.get('salary')}
  Source:   {m.get('source')}
  URL:      {m.get('url')}
  Snippet:  {r['text'][:300]}
---"""
    return output


def get_resume_summary() -> str:
    """RAG: retrieve key info from resume"""
    queries = [
        "skills and technologies",
        "work experience and roles",
        "education and certifications"
    ]
    summary = ""
    for q in queries:
        results = retrieve(q, collection_name="resume", top_k=2)
        for r in results:
            summary += r["text"] + "\n"
    return summary


# ── Tool definitions for Groq ────────────────────────────────────────

tools = [
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": "Search job listings from ChromaDB using a query. Use this to find jobs matching specific skills or roles.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query e.g. 'Java Spring Boot microservices'"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of jobs to retrieve. Must be a whole number like 5, not a string."
}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_resume_summary",
            "description": "Retrieve the candidate's resume summary including skills, experience, and education.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    }
]


# ── Tool executor ────────────────────────────────────────────────────

def execute_tool(tool_name: str, tool_args: dict) -> str:
    """Execute the tool the agent requested"""
    if tool_name == "search_jobs":
        return search_jobs(
            query=tool_args.get("query", ""),
            top_k=int(tool_args.get("top_k", 5))  # force integer
        )
    elif tool_name == "get_resume_summary":
        return get_resume_summary()
    else:
        return f"Unknown tool: {tool_name}"


# ── Agent loop ───────────────────────────────────────────────────────

def run_agent(user_query: str):
    """Run the job search agent"""
    print(f"\n🤖 Agent thinking...\n")

    messages = [
        {
            "role": "system",
            "content": """You are an expert job search assistant.
Your job is to:
1. First retrieve the candidate's resume using get_resume_summary
2. Search for relevant jobs using search_jobs based on their skills
3. Analyze each job against the candidate's profile
4. Return a ranked list of top 5 jobs with:
   - Match score (0-100%)
   - Why it's a good fit
   - Any skill gaps
   - Direct URL to apply
Be specific, honest, and helpful."""
        },
        {
            "role": "user",
            "content": user_query
        }
    ]

    # Agent loop — keeps going until done
    while True:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        message = response.choices[0].message

        # If agent wants to call a tool
        if message.tool_calls:
            # Add agent's message to history
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    } for tc in message.tool_calls
                ]
            })

            # Execute each tool and add results
            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)

                print(f"🔧 Agent using tool: {tool_name}")
                if tool_args:
                    print(f"   Args: {tool_args}")

                result = execute_tool(tool_name, tool_args)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })

        # If agent is done — return final answer
        else:
            print("\n" + "="*60)
            print("🎯 AGENT RESULT:")
            print("="*60)
            print(message.content)
            print("="*60)
            break


# Quick test
if __name__ == "__main__":
    run_agent("Find me the best job matches based on my resume and rank them by fit.")
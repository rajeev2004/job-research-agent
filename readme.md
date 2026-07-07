# AI Agents — Learning Journey

A hands-on learning project where I built 7 progressively complex AI agents from scratch — starting from a basic LLM call all the way to a deployed web app with a FastAPI backend and HTML frontend.

---

## What I Built

| File | What it does |
|------|-------------|
| `01_basic_chat.py` | Basic LLM response using Groq API |
| `02_tool_use.py` | LLM + real web search using Tavily |
| `03_agent.py` | Chatbot with conversation memory, web search, and calculator |
| `04_langgraph_agent.py` | Same agent rebuilt in LangGraph with SQLite persistent memory |
| `05_multi_agent.py` | Multi-agent system with a supervisor, research agent, and writer agent |
| `06_job_research_agent.py` | Job research pipeline — searches skills, salary, companies, interview questions and generates a report |
| `07_api.py` | FastAPI backend exposing the job research agent as a REST API |
| `index.html` | Frontend web UI to interact with the job research agent from a browser |

---

## Tech Stack

- **Python** — core language
- **LangGraph** — agent orchestration framework
- **LangChain** — LLM integrations
- **Groq** — LLM provider (Qwen, Llama models)
- **Tavily** — real-time web search API
- **FastAPI** — Python web framework for the API
- **SQLite** — persistent memory and caching
- **HTML/CSS/JavaScript** — frontend UI
- **marked.js** — markdown to HTML rendering

---

## How to Run Locally

**1. Clone the repo**
```bash
git clone https://github.com/yourusername/web-search-agent
cd web-search-agent
```

**2. Create virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install groq langgraph langchain-groq langchain-core tavily-python fastapi uvicorn langgraph-checkpoint-sqlite
```

**4. Set API keys**
```bash
export GROQ_API_KEY="your-groq-key"
export TAVILY_API_KEY="your-tavily-key"
```


**5. Run the web app**
```bash
uvicorn 07_api:app --reload --port 8001
```
Then open `index.html` in your browser.

---

## Key Concepts I Learned

- How LLM APIs work — messages array, tool use, agent loop
- Building agents from scratch using raw Groq SDK
- LangGraph — graphs, nodes, edges, state management
- Multi-agent coordination with a supervisor pattern
- SQLite checkpointing for persistent memory and caching
- Building and deploying a REST API with FastAPI
- Connecting a frontend to a Python backend

---

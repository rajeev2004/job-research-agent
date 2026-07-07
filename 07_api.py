from fastapi import FastAPI
from pydantic import BaseModel
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from tavily import TavilyClient
from typing import TypedDict
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
import re
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# llm and tavily
llm = ChatGroq(model="qwen/qwen3.6-27b", max_tokens=4096)
tavily = TavilyClient()

# state
class researchAgent(TypedDict):
    job_title: str
    skill_report: str
    salary_report: str
    company_report: str
    interview_question: str
    summary_report: str

# request model
class JobRequest(BaseModel):
    job_title: str

# nodes
def job_title_cleanup(state: researchAgent):
    job_title = state["job_title"]
    prompt = f"Fix any spelling mistakes in this job title and return only the corrected job title, nothing else: {job_title}"
    updated_job_title = llm.invoke(prompt)
    clean = re.sub(r'<think>.*?</think>', '', updated_job_title.content, flags=re.DOTALL).strip()
    return {"job_title": clean}

def research_skill(state: researchAgent):
    job_title = state["job_title"]
    skill_result = tavily.search(query=f"Required skills for {job_title} in 2026", max_results=3)
    return {"skill_report": str(skill_result)}

def research_salary(state: researchAgent):
    job_title = state["job_title"]
    salary_result = tavily.search(query=f"Average salary for {job_title} in 2026", max_results=3)
    return {"salary_report": str(salary_result)}

def research_company(state: researchAgent):
    job_title = state["job_title"]
    company_result = tavily.search(query=f"Companies actively hiring for {job_title} right now", max_results=3)
    return {"company_report": str(company_result)}

def research_interview_questions(state: researchAgent):
    job_title = state["job_title"]
    interview_questions = tavily.search(query=f"Interview questions for {job_title} frequently asked", max_results=3)
    return {"interview_question": str(interview_questions)}

def write_report(state: researchAgent):
    prompt = f"""Write a professional job market report for: {state["job_title"]}

    Skills: {state["skill_report"][:500]}
    Salary: {state["salary_report"][:500]}
    Interview: {state["interview_question"][:500]}
    Companies: {state["company_report"][:500]}

    Summarize clearly with sections for Skills, Salary, Interview Tips, and Companies."""
    summary = llm.invoke(prompt)
    return {"summary_report": str(summary.content)}

# build graph
graph = StateGraph(researchAgent)
graph.add_node("job_title_cleanup", job_title_cleanup)
graph.add_node("research_skill", research_skill)
graph.add_node("research_salary", research_salary)
graph.add_node("research_company", research_company)
graph.add_node("interview_question", research_interview_questions)
graph.add_node("write_report", write_report)
graph.set_entry_point("job_title_cleanup")
graph.add_edge("job_title_cleanup", "research_skill")
graph.add_edge("research_skill", "research_salary")
graph.add_edge("research_salary", "research_company")
graph.add_edge("research_company", "interview_question")
graph.add_edge("interview_question", "write_report")
graph.add_edge("write_report", END)

# memory
conn = sqlite3.connect("api_research.db", check_same_thread=False)
memory = SqliteSaver(conn)
agent = graph.compile(checkpointer=memory)

# API route
@app.post("/research")
def research(request: JobRequest):
    cleaned = re.sub(r'<think>.*?</think>', '', 
        llm.invoke(f"Fix spelling in this job title, return only corrected title: {request.job_title}").content, 
        flags=re.DOTALL).strip()
    
    config = {"configurable": {"thread_id": cleaned.lower()}}
    existing = agent.get_state(config)
    
    if existing.values.get("summary_report"):
        content = existing.values["summary_report"]
    else:
        result = agent.invoke({
            "job_title": cleaned,
            "skill_report": "",
            "salary_report": "",
            "company_report": "",
            "interview_question": "",
            "summary_report": ""
        }, config)
        content = result["summary_report"]
    
    content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
    return {"job_title": cleaned, "report": content}
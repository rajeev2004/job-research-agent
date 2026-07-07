from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
import operator
from tavily import TavilyClient
from typing import TypedDict, Literal, Annotated
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
import re

#llm
llm=ChatGroq(model="qwen/qwen3.6-27b", max_tokens=4096)

tavily= TavilyClient()

#state of agent
class researchAgent(TypedDict):
    job_title: str
    skill_report: str
    salary_report: str
    company_report: str
    interview_question: str
    summary_report: str

# #tools
# tools=[
#     {
#         "type":"function",
#         "function":{
#             "name":"web_search",
#             "des"
#         }

#     }
# ]

#1st node-> job title refining
def job_title_cleanup(state: researchAgent):
    job_title= state["job_title"]
    prompt= f"Fix any spelling mistakes in this job title and return only the corrected job title, nothing else: {job_title}"
    updated_job_title= llm.invoke(prompt)
    clean = re.sub(r'<think>.*?</think>', '', updated_job_title.content, flags=re.DOTALL).strip()
    return {"job_title": clean}

# 2nd node -> research skills for a particular job title
def research_skill(state: researchAgent):
    job_title= state["job_title"]
    print("Searching skills needed for this job even though you might ignore it 😂😂")
    skill_result= tavily.search(query= f"Required skills for {job_title} in 2026", max_results=3)
    return {"skill_report": str(skill_result)}

# 3rd node -> research the salary for the job title
def research_salary(state: researchAgent):
    print("Searching the pocketmoney you will get because the market is doomed 😂😂")
    job_title= state["job_title"]
    salary_result= tavily.search(query= f"Average salary for {job_title} in 2026", max_results=3)
    return {"salary_report": str(salary_result)}

# 4th node -> research about the company that are actively hiring for that role
def research_company(state: researchAgent):
    print("Searching the company which is still hiring in this AI era 😂😂")
    job_title= state["job_title"]
    company_result= tavily.search(query= f"Companies that are actively hiring for {job_title} role right now", max_results=3)
    return {"company_report": str(company_result)}

#5th node-> Adding/researching about the interview questions
def research_interview_questions(state: researchAgent):
    print("Searching about the interview questions, even though there is less than 1% chance of you getting it 😂😂")
    job_title= state["job_title"]
    research_company= state["company_report"]
    interview_questions= tavily.search(query= f"Interview questions for the job title {job_title} that are frequently asked", max_results=3)
    return {"interview_question": str(interview_questions)}

# 6th node -> writing the final report
def write_report(state: researchAgent):
    prompt= f"""Act like a professional report summarization tool summarize this information such that user can easily understand all the information
    job title: {state["job_title"]}
    skills required for the job : {state["skill_report"]}
    Average salary for this job: {state["salary_report"]}
    Interview questions to prepare: {state["interview_question"]}
    Companies that are actively hiring for this job: {state["company_report"]}"""
    print("writing report...")
    summary= llm.invoke(prompt)
    return {"summary_report": str(summary.content)}

# Building the graph
graph= StateGraph(researchAgent)

# Adding nodes
graph.add_node("job_title_cleanup", job_title_cleanup)
graph.add_node("research_skill", research_skill)
graph.add_node("research_salary", research_salary)
graph.add_node("research_company", research_company)
graph.add_node("interview_question", research_interview_questions)
graph.add_node("write_report", write_report)

# setting entry point
graph.set_entry_point("job_title_cleanup") 

# Adding edges
graph.add_edge("job_title_cleanup", "research_skill")
graph.add_edge("research_skill", "research_salary")
graph.add_edge("research_salary", "research_company")
graph.add_edge("research_company", "interview_question")
graph.add_edge("interview_question", "write_report")
graph.add_edge("write_report", END)

#setting up the memory
conn= sqlite3.connect("research_agent.db", check_same_thread=False)
memory= SqliteSaver(conn)

#compiling the agent
agent=graph.compile(checkpointer=memory)

print("Enter the job title you want to research about! Type quit to exit")

# Main-loop
while True:
    user_input=input("you: ")
    if user_input=="quit":
        break
    print("\ngenerating.....\n")

    # clean the title first
    response = llm.invoke(f"Fix spelling in this job title, return only the corrected title: {user_input}")
    cleaned = re.sub(r'<think>.*?</think>', '', response.content, flags=re.DOTALL).strip()
    config = {"configurable": {"thread_id": cleaned.lower()}}
    existing= agent.get_state(config)
    if existing.values.get("summary_report"):
        result= existing.values
    else:
        result = agent.invoke({"job_title": cleaned, "skill_report": "", "salary_report": "", "company_report": "", "interview_question": "", "summary_report": ""}, config)
    content = re.sub(r'<think>.*?</think>', '', result['summary_report'], flags=re.DOTALL).strip()
    filename = result['job_title'].replace(" ", "_") + ".txt"
    with open(filename, "w") as f:
        f.write(content)
    print(f"\nReport saved to {filename}")
    print(f"\nFinal Report:\n{content}")

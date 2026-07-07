from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from typing import TypedDict, Annotated, Literal
import operator
from tavily import TavilyClient
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

# llm

llm = ChatGroq(model="qwen/qwen3.6-27b", max_tokens=1024)

# tavily
tavily = TavilyClient()

# state
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    next: str

# research agent — searches the web
def research_agent(state: AgentState):
    messages = state["messages"]
    system = SystemMessage(content="You are a research agent. Search the web to find information about the user's question. Always use the search tool.")
    
    research_llm = llm.bind_tools([{
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for information",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    }
                },
                "required": ["query"],
                "additionalProperties": False
            }
        }
    }])
    
    response = research_llm.invoke([system] + messages)
    
    # if it wants to search, run the search
    if response.tool_calls:
        tool_call = response.tool_calls[0]
        results = tavily.search(query=tool_call["args"]["query"], max_results=3)
        return {"messages": [response, ToolMessage(content=str(results), tool_call_id=tool_call["id"])]}
    
    return {"messages": [response]}

# writer agent — summarizes research into clean answer
def writer_agent(state: AgentState):
    messages = state["messages"]
    system = SystemMessage(content="You are a writer agent. Summarize the research results into a clean answer. Do NOT use any tools. Do NOT search. Just write the answer based on what you already have.")
    response = llm.invoke([system] + messages)
    return {"messages": [response]}

# supervisor — decides which agent to call
def supervisor(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    
    # if last message is from human → research
    if isinstance(last_message, HumanMessage):
        return {"messages": [], "next": "research"}
    
    # if last message is a tool result → write
    elif isinstance(last_message, ToolMessage):
        return {"messages": [], "next": "writer"}
    
    # if last message is from AI (writer finished) → end
    else:
        return {"messages": [], "next": "end"}
    
# build the graph
graph = StateGraph(AgentState)

# add nodes
graph.add_node("supervisor", supervisor)
graph.add_node("research_agent", research_agent)
graph.add_node("writer_agent", writer_agent)

# add edges
graph.set_entry_point("supervisor")

def route(state: AgentState):
    return state["next"]

graph.add_conditional_edges("supervisor", route, {
    "research": "research_agent",
    "writer": "writer_agent",
    "end": END
})

graph.add_edge("research_agent", "supervisor")
graph.add_edge("writer_agent", "supervisor")

# compile
conn = sqlite3.connect("multi_agent_memory.db", check_same_thread=False)
memory = SqliteSaver(conn)
agent = graph.compile(checkpointer=memory)

# main loop
print("Multi-Agent ready! Type 'quit' to exit.")

while True:
    user_input = input("You: ")
    if user_input == "quit":
        break
    
    config = {"configurable": {"thread_id": "2"}}
    result = agent.invoke({
        "messages": [HumanMessage(content=user_input)],
        "next": ""
    }, config)
    
    final_message = result["messages"][-1]
    print(f"\nAgent: {final_message.content}\n")
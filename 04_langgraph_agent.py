from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from typing import TypedDict, Annotated
import operator
import json
from tavily import TavilyClient
from langgraph.checkpoint.sqlite import SqliteSaver

# state
class AgentState(TypedDict):                                   # Need TYpedDict as it stores/passes the state internally as a dictionary. We need Annotated as TypedDict cannot be used to pass metadata.
    messages: Annotated[list, operator.add]

# llm
llm = ChatGroq(model="qwen/qwen3.6-27b", max_tokens=1024)

# tavily
tavily = TavilyClient()

# tools definition
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for information about a topic",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up on the web"
                    }
                },
                "required": ["query"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Solve a mathematical expression",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to solve"
                    }
                },
                "required": ["expression"],
                "additionalProperties": False
            }
        }
    }
]

# bind tools to llm
llm_with_tools = llm.bind_tools(tools)

def call_llm(state: AgentState):
    messages = state["messages"][-3:]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def run_tools(state: AgentState):
    last_message = state["messages"][-1]
    tool_call = last_message.tool_calls[0]
    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    if tool_name == "search_web":
        result = tavily.search(query=tool_args["query"], max_results=3)
    elif tool_name == "calculate":
        result = eval(tool_args["expression"])

    tool_message = ToolMessage(
        content=str(result),
        tool_call_id=tool_call["id"]
    )
    return {"messages": [tool_message]}

def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "run_tools"
    return END

# build the graph
graph = StateGraph(AgentState)

# add nodes
graph.add_node("call_llm", call_llm)
graph.add_node("run_tools", run_tools)

# add edges
graph.set_entry_point("call_llm")
graph.add_conditional_edges("call_llm", should_continue)
graph.add_edge("run_tools", "call_llm")

# compile
import sqlite3
conn = sqlite3.connect("memory.db", check_same_thread=False)        # check_same_thread=False is used so that multiple threads can access and run simultaneously as SQLite only allows 1 thread at a time.
memory = SqliteSaver(conn)
agent = graph.compile(checkpointer=memory)

print("Agent ready! Type 'quit' to exit.")

from langchain_core.messages import SystemMessage

config = {"configurable": {"thread_id": "1"}}

while True:
    user_input = input("You: ")
    if user_input == "quit":
        break
    
    result = agent.invoke({
        "messages": [
            SystemMessage(content="You are a helpful assistant. Use search_web for news and facts. Use calculate for math. Always give a complete answer."),
            HumanMessage(content=user_input)
        ]
    }, config)
    
    final_message = result["messages"][-1]
    print(f"\nAgent: {final_message.content}\n")
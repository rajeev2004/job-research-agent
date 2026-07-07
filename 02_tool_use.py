from groq import Groq 
import json
from tavily import TavilyClient
client = Groq()
tavily=TavilyClient()

# define a tool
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
    }
]

# fake search function for now
def search_web(query):
    results = tavily.search(query=query, max_results=3)
    return results
messages = [
    {"role": "system", "content":"You are a helpful search assistant. When you get search results, always summarize them in 3 bullet points."},
    {"role": "user", "content": "Search for latest news about AI agents"},
]
# first LLM call — it decides to use the tool
response = client.chat.completions.create(
    model="qwen/qwen3.6-27b",
    messages=messages,
    tools=tools
)
print("LLM decision:", response.choices[0].message.tool_calls)
# check if it wants to use a tool
if response.choices[0].message.tool_calls:
    tool_call = response.choices[0].message.tool_calls[0]
    tool_name = tool_call.function.name
    tool_args = json.loads(tool_call.function.arguments)

    print(f"Tool called: {tool_name}")
    print(f"With args: {tool_args}")

    # execute the tool
    result = search_web(tool_args["query"])
    print(f"Tool result: {result}")
    # send results back to LLM
    messages.append({"role": "assistant", "tool_calls": response.choices[0].message.tool_calls, "content": ""})
    messages.append({"role": "tool", "content": str(result), "tool_call_id": tool_call.id})

    # second LLM call — reads results and summarizes
    final_response = client.chat.completions.create(
        model="qwen/qwen3.6-27b",
        messages=messages,
        tools=tools
    )

    print("\nFinal answer:")
    print(final_response.choices[0].message.content)
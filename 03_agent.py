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
    },
    {
        "type":"function",
        "function":{
            "name":"calculate",
            "description": "solve the matematical expression given as a string",
            "parameters":{
                "type":"object",
                "properties":{
                    "expression":{
                        "type":"string",
                        "description":"The mathematical expression to solve"
                    }
                },
                "required":["expression"],
                "additionalProperties":False
            }
        }
    }
]


def search_web(query):
    results = tavily.search(query=query, max_results=3)
    return results

def calculate(expression):
    return eval(expression)
messages = [
    {"role": "system", "content":"You are a helpful search assistant. When you get search results, always summarize them in 3 bullet points."},
]
while True:
    user_input=input("You: ")
    if user_input=="quit":
        break
    else:
        messages.append({"role":"user", "content":user_input})
        response=client.chat.completions.create(
            model="qwen/qwen3.6-27b",
            messages=messages,
            tools=tools
        )
        if(response.choices[0].message.tool_calls):
            tool_call = response.choices[0].message.tool_calls[0]
            tool_name = tool_call.function.name
            tool_args = json.loads(tool_call.function.arguments)
            current_result=''
            if tool_name=="search_web":
                current_result=search_web(tool_args["query"])
            if tool_name=="calculate":
                current_result=calculate(tool_args["expression"])
            messages.append({"role":"assistant","tool_calls":response.choices[0].message.tool_calls,"content":""})      #"tool_calls" expect a list not an object that is why we cannot write tool_call
            messages.append({"role":"tool","content":str(current_result),"tool_call_id": tool_call.id})
            final_response = client.chat.completions.create(
                model="qwen/qwen3.6-27b",
                messages=messages,
                tools=tools
            )
            print("\nFinal Answer:")
            print(final_response.choices[0].message.content)
            messages.append({"role": "assistant", "content": final_response.choices[0].message.content})
        else:
            print("\nFinal Answer:")
            print(response.choices[0].message.content)
            messages.append({"role": "assistant", "content": response.choices[0].message.content})

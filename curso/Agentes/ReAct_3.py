import os
from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage # The foundational class for all message types in LangGraph
from langchain_core.messages import ToolMessage # Passes data back to LLM after it calls a tool such as the content and the tool_call_id
from langchain_core.messages import SystemMessage # Message for providing instructions to the LLM
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

load_dotenv()

# Annotated - provides additional context without affecting the type itself

# Sequence - to automatically handle the state updates for sequences such as by adding new messages to a chat history

# Reducer function
# Rule that controls how updates from nodes are combined wth existing state
# Tell us how to merge new data into the current state
# Without a reducer, updates would have replaced the existing value entirely!


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool # Decorator to define a tool that can be called by the LLM
def add(a: int, b:int):
    """This is an addition function that adds 2 numbers together"""

    return a + b

@tool
def subtract(a: int, b: int):
    """Subtraction function"""
    return a - b

@tool
def multiply(a: int, b: int):
    """Multiplication function"""
    return a * b

tools = [add, subtract, multiply]  # List of tools that can be used by the LLM

model = ChatOpenAI(model = "gpt-4o-mini", api_key=os.getenv("API_KEY_OPENAI")).bind_tools(tools)

def model_call(state:AgentState) -> AgentState: # Node to call the model with the current state
    system_prompt = SystemMessage(content=
        "You are my AI assistant, please answer my query to the best of your ability and in spanish language. "
    )
    response = model.invoke([system_prompt] + state["messages"])
    return {"messages": [response]}

def should_continue(state: AgentState):  #This is a conditional edge
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls:
        return "end"
    else:
        return "continue"


graph = StateGraph(AgentState)
graph.add_node("our_agent", model_call)

tool_node = ToolNode(tools=tools)
graph.add_node("tools", tool_node)

graph.set_entry_point("our_agent")

graph.add_conditional_edges(
    "our_agent",
    should_continue,
    {
        "continue": "tools",
        "end": END,
    },
)

graph.add_edge("tools", "our_agent")
app = graph.compile()

def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

inputs = {"messages": [("user", "Add 40 + 12, 67 + 3. Besides 1-9 and then multiply the result by 6. Also tell me a joke please.")]}
print_stream(app.stream(inputs, stream_mode="values"))
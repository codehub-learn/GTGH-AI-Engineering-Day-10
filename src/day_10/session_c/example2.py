# Import necessary libraries
import httpx
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
import datetime
from typing import Type, TypedDict, Annotated, List
import asyncio
import os
from langchain_core.messages import BaseMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages

from dotenv import load_dotenv

load_dotenv()


# Define the input schema for the tool using Pydantic.
class WeatherInput(BaseModel):
    """Input model for the WeatherSearchTool."""

    location: str = Field(
        description="The city for which to get the weather forecast, e.g., 'Athens'."
    )


# Define the custom tool class by inheriting from BaseTool.
class WeatherSearchTool(BaseTool):
    """A tool to find the weather forecast for a specific location."""

    # FIX: Added type annotations (: str) to the class attributes.
    # Pydantic V2 requires this for fields that override a parent class's fields.
    name: str = "weather_search"
    description: str = (
        "Useful for finding the weather forecast for a specific location."
    )
    args_schema: Type[WeatherInput] = (
        WeatherInput  # FIX: Use Type[YourModel] for args_schema
    )

    # The asynchronous method that contains the tool's core logic.
    async def _arun(self, location: str) -> str:
        """
        The asynchronous execution logic for the weather tool.
        It takes a location, finds its coordinates, calls a weather API, and returns the forecast.
        """
        city_coords = {
            "Athens": {"lat": 37.98, "lon": 23.73},
            "Paris": {"lat": 48.85, "lon": 2.35},
            "London": {"lat": 51.50, "lon": -0.12},
        }

        if location not in city_coords:
            return (
                f"Error: I do not have the coordinates for the location '{location}'."
            )

        coords = city_coords[location]
        lat = coords["lat"]
        lon = coords["lon"]
        today = datetime.date.today().isoformat()

        api_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&daily=temperature_2m_max&timezone=auto&start_date={today}&end_date={today}"

        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(api_url)
                response.raise_for_status()
                data = response.json()

                max_temp = data["daily"]["temperature_2m_max"][0]
                return f"The weather forecast for {location} today is: maximum temperature of {max_temp}°C."

        except httpx.HTTPStatusError as e:
            return f"Error: An HTTP error occurred while calling the API: {e.response.status_code}"
        except Exception as e:
            return f"Error: An unexpected error occurred: {e}"

    # The synchronous version is not implemented for this async-first tool.
    def _run(self, location: str) -> str:
        """Synchronous execution is not supported."""
        raise NotImplementedError("This tool only supports asynchronous execution.")


# --- LangGraph Setup ---


# 1. Define the State for the graph
# The state is a dictionary that will be passed between nodes.
# `add_messages` is a special reducer that appends new messages to the list.
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


# 2. Define the Nodes


# The first node is the "agent" itself: it calls the LLM
async def call_model(state: AgentState):
    """Calls the LLM to decide the next action."""
    response = await llm_with_tools.ainvoke(state["messages"])
    return {"messages": [response]}


# The second node is the pre-built ToolNode for executing tools
tools = [WeatherSearchTool()]
tool_node = ToolNode(tools)


# 3. Define the routing logic (Edges)
def should_continue(state: AgentState) -> str:
    """
    Determines the next step.
    If the last message is a tool call, route to the 'tools' node.
    Otherwise, the model has produced a final answer, so we end.
    """
    last_message = state["messages"][-1]
    # Only AI messages have tool_calls attribute
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        return "tools"
    return "end"


# --- Main function to build and run the graph ---
async def main():
    """Builds and runs the LangGraph agent."""

    # Set up the model with our tool definition
    global llm_with_tools
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL_NAME", "gpt-4-turbo"),
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_ENDPOINT"),
        temperature=0,
    )
    llm_with_tools = llm.bind_tools(tools)

    # 4. Construct the Graph
    workflow = StateGraph(AgentState)

    # Add the nodes
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)

    # Set the entry point
    workflow.set_entry_point("agent")

    # Add the conditional edge for routing
    workflow.add_conditional_edges(
        "agent", should_continue, {"tools": "tools", "end": "__end__"}
    )

    # Add the edge that always goes from the tools back to the agent
    workflow.add_edge("tools", "agent")

    # 5. Compile the graph into a runnable app
    app = workflow.compile()

    print("Invoking graph...")

    # 6. Run the graph with an initial input
    # The `astream` method lets us see the output from each step as it happens.
    async for event in app.astream(
        {"messages": [("human", "What is the max temperature in Athens today?")]},
    ):
        for key, value in event.items():
            print(f"--- Output from node: '{key}' ---")
            print(value)
        print("\n")


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set.")
    else:
        asyncio.run(main())

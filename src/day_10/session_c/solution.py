# This is an anser.

import asyncio
import os
from typing import TypedDict, Annotated, List, Type
import datetime
# --- Imports from LangChain & LangGraph ---
from pydantic import BaseModel, Field
from langchain.tools import BaseTool
from langchain_core.messages import BaseMessage, ToolMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages

# --- Setup API Key ---
from dotenv import load_dotenv
load_dotenv()


# ==============================================================================
# Part 1: Tool Definitions
# ==============================================================================

# --- Flight Tool ---
class FlightSearchInput(BaseModel):
    """Input schema for the FlightSearchTool."""
    origin: str = Field(description="The starting city for the flight.")
    destination: str = Field(description="The destination city for the flight.")
    date: str = Field(description="The date of the flight.")

class FlightSearchTool(BaseTool):
    """Tool to search for flights."""
    name: str = "flight_search"
    description: str = "Searches for flights between an origin and destination on a given date."
    args_schema: Type[FlightSearchInput] = FlightSearchInput

    async def _arun(self, origin: str, destination: str, date: str) -> str:
        """Asynchronously searches for flights, simulating a network call."""
        print(f"Tool 'flight_search' called with: O={origin}, D={destination}, Dt={date}")
        await asyncio.sleep(2)
        
        if destination.lower() == "mars":
            raise ValueError("Flights to Mars are not available.")
            
        return f"Found a flight from {origin} to {destination} on {date} for 500 EUR."

    def _run(self, origin: str, destination: str, date: str) -> str:
        """Synchronous execution is not supported."""
        raise NotImplementedError("This tool only supports asynchronous execution.")

# --- Weather Tool ---
class WeatherSearchInput(BaseModel):
    """Input schema for the WeatherSearchTool."""
    location: str = Field(description="The location for the weather forecast.")
    date: str = Field(description="The date for the weather forecast.")

class WeatherSearchTool(BaseTool):
    """Tool to search for weather forecasts."""
    name: str = "weather_search"
    description: str = "Finds the weather forecast for a specific location and date."
    args_schema: Type[WeatherSearchInput] = WeatherSearchInput

    async def _arun(self, location: str, date: str) -> str:
        """Asynchronously gets the weather, simulating a network call."""
        print(f"Tool 'weather_search' called with: L={location}, Dt={date}")
        await asyncio.sleep(1.5)
        
        return f"The weather in {location} on {date} will be sunny."

    def _run(self, location: str, date: str) -> str:
        """Synchronous execution is not supported."""
        raise NotImplementedError("This tool only supports asynchronous execution.")

# ==============================================================================
# Part 2: Agent Graph Construction
# ==============================================================================

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

tools = [FlightSearchTool(), WeatherSearchTool()]
tool_map = {tool.name: tool for tool in tools}

async def agent_node(state: AgentState):
    """Calls the LLM to decide the next action."""
    print("\n--- Agent Node ---")
    response = await llm_with_tools.ainvoke(state["messages"])
    return {"messages": [response]}

async def tool_node(state: AgentState) -> dict:
    """Concurrently executes tools and handles errors."""
    print("\n--- Tool Node ---")
    last_message = state["messages"][-1]
    tool_calls = last_message.tool_calls
    
    tasks = []
    for call in tool_calls:
        async def _execute_tool(call):
            tool = tool_map[call["name"]]
            try:
                result = await tool.ainvoke(call["args"])
            except Exception as e:
                result = f"Error: {e}"
            
            return ToolMessage(content=str(result), tool_call_id=call["id"])
            
        tasks.append(_execute_tool(call))
        
    tool_messages = await asyncio.gather(*tasks)
    
    return {"messages": tool_messages}

def should_continue(state: AgentState) -> str:
    """Determines the next step in the graph."""
    if isinstance(state["messages"][-1], AIMessage) and state["messages"][-1].tool_calls:
        return "tools"
    return "end"

def create_async_agent_graph():
    """Creates and compiles the LangGraph agent."""
    global llm_with_tools
    llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL_NAME", "gpt-4-turbo"),
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_ENDPOINT"),
            temperature=0
        )
    llm_with_tools = llm.bind_tools(tools)
    
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)
    
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "end": "__end__"}
    )
    workflow.add_edge("tools", "agent")
    
    return workflow.compile()

# ==============================================================================
# Part 3: Asynchronous Execution
# ==============================================================================

travel_agent = create_async_agent_graph()

async def main():
    """Main function to test the agent."""
    
    print("--- Testing concurrent success ---")
    # A date in the future
    future_date = (datetime.date.today() + datetime.timedelta(days=7)).strftime("%Y-%m-%d")
    input_success = f"Find me a flight to Paris from Athens for {future_date} and tell me the weather there."
    
    final_state_success = await travel_agent.ainvoke(
        {"messages": [("user", input_success)]}
    )
    print("\n--- Final Answer (Success) ---")
    print(final_state_success['messages'][-1].content)

    print("\n\n--- Testing error handling ---")
    input_error = f"I want to book a flight to Mars and know the weather there on {future_date}."
    
    final_state_error = await travel_agent.ainvoke(
        {"messages": [("user", input_error)]}
    )
    print("\n--- Final Answer (Error) ---")
    print(final_state_error['messages'][-1].content)

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set.")
    else:
        # To avoid issues in some environments (like Jupyter), get or create a new event loop
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        loop.run_until_complete(main())
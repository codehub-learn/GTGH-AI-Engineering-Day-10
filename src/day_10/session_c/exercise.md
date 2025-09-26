# Exercise: Asynchronous Travel Agent with LangGraph

> 🎯 **Goal**: To build an agent with LangGraph that can execute multiple asynchronous tools in parallel to answer travel queries, while also gracefully handling potential errors.

---

### 🧠 Key Concepts to Apply

* **Concurrent Execution**: The agent should be able to call a flight tool and a weather tool simultaneously, reducing the total wait time.
* **Async Graph**: The entire LangGraph logic should be executable asynchronously using the `ainvoke` method.
* **Structured & Async Tools**: You will create custom tools as `BaseTool` classes with Pydantic schemas, which will implement the asynchronous `_arun` method to simulate network calls.
* **Error Handling**: The tools must return a clear error message instead of crashing the agent.

---

## Part 1: Create Structured & Async Tools

Your first task is to create two custom tools.

#### 📋 Your Task:

1.  **Create the `FlightSearchTool`**:
    * Define it as a `BaseTool` that has an `args_schema` (a Pydantic `BaseModel`) which accepts the parameters: `origin`, `destination`, and `date`.
    * Implement the asynchronous `_arun` method. Inside the method:
        * Use `await asyncio.sleep(2)` to simulate a slow API call for flights.
        * Add a check: if the `destination` is `"Mars"`, it should raise a `ValueError("Flights to Mars are not available.")`.
        * Otherwise, it should return a success message, e.g., `"Found a flight to {destination} for 500 EUR."`.

2.  **Create the `WeatherSearchTool`**:
    * Define it as a `BaseTool` with an `args_schema` that accepts `location` and `date`.
    * Implement the `_arun` method:
        * Use `await asyncio.sleep(1.5)` to simulate a weather API call.
        * It should return a success message, e.g., `"The weather in {location} will be sunny."`.

---

## Part 2: Build the Asynchronous Agent Graph

Now, you will connect the tools to an agent that can call them in parallel.

#### 📋 Your Task:

1.  **Define the State**: Create a `TypedDict` for the agent's state that will contain a list of `messages`.
2.  **Define the `agent_node`**:
    * It must be an `async def` function.
    * It will call the model (`ChatOpenAI`) using the asynchronous `ainvoke` method.
3.  **Define the `tool_node` (The most important part!)**:
    * It must be an `async def` function.
    * It will receive the tool calls from the previous step.
    * It will use `asyncio.gather` to execute all the tool calls concurrently.
    * For each tool call, you will use a `try...except` block. If a tool fails (e.g., the flight to Mars), the block will catch the error and return a `ToolMessage` with the error message as its content, instead of stopping the execution.
4.  **Assemble the Graph**:
    * Create a `StateGraph`.
    * Add the `agent_node` and `tool_node`.
    * Connect the nodes and define the entry point.
    * `compile()` the graph.

---

## Part 3: Asynchronous Execution

Finally, you will call your agent and test its capabilities.

#### 📋 Code to Execute:

```python
import asyncio

# Create your graph
# travel_agent = create_async_agent_graph() 

async def main():
    # 1. Test successful concurrent execution
    print("--- Testing concurrent success ---")
    input_success = "Find me a flight to Paris from Athens for next Friday and tell me the weather there."
    result_success = await travel_agent.ainvoke({"messages": [("user", input_success)]})
    print(result_success['messages'][-1].content)

    # 2. Test error handling
    print("\n--- Testing error handling ---")
    input_error = "I want to book a flight to Mars and know the weather."
    result_error = await travel_agent.ainvoke({"messages": [("user", input_error)]})
    print(result_error['messages'][-1].content)

# Run the main async function
# asyncio.run(main())
# Demonstrates a basic asynchronous workflow using LangGraph

from langgraph.graph import StateGraph, END
from typing import TypedDict
import asyncio
import time

# Defines the structure of the workflow state
class State(TypedDict):
    text: str
    result: str

# A simple async workflow with two steps: process and finish
class SimpleWorkflow:
    def __init__(self):
        # Create and configure the workflow graph
        workflow = StateGraph(State)
        workflow.add_node("process", self.process_step)
        workflow.add_node("finish", self.finish_step)
        workflow.set_entry_point("process")
        workflow.add_edge("process", "finish")
        workflow.add_edge("finish", END)
        self.app = workflow.compile()
    
    async def process_step(self, state):
        # First step - add some processing
        await asyncio.sleep(0.5)
        return {"text": state["text"], "result": f"Processed: {state['text']}"}
    
    async def finish_step(self, state):
        # Second step - finalize
        await asyncio.sleep(0.5)
        return {"text": state["text"], "result": f"Final: {state['result']}"}
    
    async def run(self, text):
        # Run the workflow
        result = await self.app.ainvoke({"text": text})
        return result["result"]

# Demonstrates running multiple workflows concurrently
async def workflow_demo():
    workflow = SimpleWorkflow()
    
    inputs = ["Hello", "World", "Test"]
    
    start = time.time()
    # Run all workflows at the same time
    results = await asyncio.gather(*[workflow.run(text) for text in inputs])
    end = time.time()
    
    print(f"Processed {len(inputs)} workflows in {end-start:.1f}s")
    for inp, res in zip(inputs, results):
        print(f"{inp} -> {res}")

# Runs the async workflow demo
if __name__ == "__main__":
    asyncio.run(workflow_demo())

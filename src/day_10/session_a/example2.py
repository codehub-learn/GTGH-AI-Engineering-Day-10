# This script demonstrates how to use asynchronous methods with LangChain to query a language model concurrently.

import os
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage
import asyncio
import time
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

# A simple class to interact with a language model asynchronously
class SimpleChat:
    def __init__(self):
        # Initialize the Language Model (LLM) using environment variables
        self.llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL_NAME", "gpt-4-turbo"),
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_ENDPOINT"),
            temperature=0
        )
    
    async def ask_question(self, question):
        # Sends a question to the LLM and returns the response
        message = HumanMessage(content=question)
        response = await self.llm.agenerate([[message]])
        return response.generations[0][0].text

# Demonstrates concurrent question asking using asyncio
async def chat_demo():
    chat = SimpleChat()
    
    # Ask two questions at the same time
    questions = ["What is Python?", "What is async?"]
    
    start = time.time()
    answers = await asyncio.gather(
        chat.ask_question(questions[0]),
        chat.ask_question(questions[1])
    )
    end = time.time()
    
    print(f"Got {len(answers)} answers in {end-start:.1f}s")
    for q, a in zip(questions, answers):
        print(f"Q: {q}")
        print(f"A: {a[:50]}...\n")

# Runs the async demo
if __name__ == "__main__":
    asyncio.run(chat_demo())

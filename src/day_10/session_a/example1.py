# The difference between synchronous (blocking) and 
# asynchronous (non-blocking) code execution using Python.

import asyncio
import time

# Simulates a slow synchronous data fetch
def fetch_data_sync(name):
    time.sleep(1)  # Simulate slow operation
    return f"Data for {name}"

# Simulates a slow asynchronous data fetch
async def fetch_data_async(name):
    await asyncio.sleep(1)  # Non-blocking wait
    return f"Data for {name}"

# Runs two sync fetches sequentially and measures time
def run_sync():
    start = time.time()
    result1 = fetch_data_sync("User1")
    result2 = fetch_data_sync("User2")
    end = time.time()
    print(f"Sync time: {end-start:.1f}s")
    return [result1, result2]

# Runs two async fetches concurrently and measures time
async def run_async():
    start = time.time()
    result1, result2 = await asyncio.gather(
        fetch_data_async("User1"),
        fetch_data_async("User2")
    )
    end = time.time()
    print(f"Async time: {end-start:.1f}s")
    return [result1, result2]

# Executes both sync and async demos
if __name__ == "__main__":
    print("Sync results:", run_sync())
    print("Async results:", asyncio.run(run_async()))

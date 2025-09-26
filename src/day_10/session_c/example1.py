# Import necessary libraries
import httpx
import asyncio
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
import datetime
from typing import Type # 

# Define the input schema for the tool using Pydantic.
class WeatherInput(BaseModel):
    """Input model for the WeatherSearchTool."""
    location: str = Field(description="The city for which to get the weather forecast, e.g., 'Athens'.")

# Define the custom tool class by inheriting from BaseTool.
class WeatherSearchTool(BaseTool):
    """A tool to find the weather forecast for a specific location."""

    name: str = "weather_search"
    description: str = "Useful for finding the weather forecast for a specific location."
    args_schema: Type[WeatherInput] = WeatherInput 

    # The asynchronous method that contains the tool's core logic.
    async def _arun(self, location: str) -> str:
        """
        The asynchronous execution logic for the weather tool.
        It takes a location, finds its coordinates, calls a weather API, and returns the forecast.
        """
        city_coords = {
            "Athens": {"lat": 37.98, "lon": 23.73},
            "Paris": {"lat": 48.85, "lon": 2.35},
            "London": {"lat": 51.50, "lon": -0.12}
        }

        if location not in city_coords:
            return f"Error: I do not have the coordinates for the location '{location}'."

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
                
                max_temp = data['daily']['temperature_2m_max'][0]
                return f"The weather forecast for {location} today is: maximum temperature of {max_temp}°C."

        except httpx.HTTPStatusError as e:
            return f"Error: An HTTP error occurred while calling the API: {e.response.status_code}"
        except Exception as e:
            return f"Error: An unexpected error occurred: {e}"

    # The synchronous version is not implemented for this async-first tool.
    def _run(self, location: str) -> str:
        """Synchronous execution is not supported."""
        raise NotImplementedError("This tool only supports asynchronous execution.")

async def main():
    """The main function to create and run our tool."""
    print("Testing the WeatherSearchTool...")
    
    # 1. Instantiate the tool
    weather_tool = WeatherSearchTool()
    
    # 2. Call the tool's public 'arun' method with the desired input
    # LangChain's BaseTool provides the .arun() wrapper for our _arun() method.
    result = await weather_tool.arun(tool_input="Athens")
    
    # 3. Print the result
    print(result)

# This is the standard way to run the main async function from a script.
if __name__ == "__main__":
    asyncio.run(main())
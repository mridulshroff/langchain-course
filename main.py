from typing import List

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from tavily import TavilyClient
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

load_dotenv() 
tavily = TavilyClient()

class Source(BaseModel):
    """Schema for source used by the agent"""
    url:str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""
    answer:str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(default_factory=list, description="List of sources used to generate the answer")

@tool
def search(query: str) -> str:
    """
    Tool that searches over the internet for a given query and returns the result.
    Args:
        query (str): The search query.
    Returns:
        str: The search result.
    """
    print(f"Searching for: {query}")
    return tavily.search(query=query)

def main():
    llm = ChatOpenAI(model="gpt-6.1-terra")
    agent = create_agent(llm, tools=[TavilySearch()], response_format=AgentResponse)
    messages = [
        HumanMessage(content="Find me 3 job openings in India for SDE 2 and tech stack including Java and AWS, use sites like LinkedIn, Naukri")
    ]
    response = agent.invoke({"messages": messages})
    print(response["structured_response"].answer)
    print(response["structured_response"].sources)


if __name__ == "__main__":
    main()

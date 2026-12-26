from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from tavily import TavilyClient
from langchain_tavily import TavilySearch

load_dotenv() 
tavily = TavilyClient()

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
    llm = ChatOpenAI(model="gpt-6-luna")
    agent = create_agent(llm, tools=[TavilySearch()])
    messages = [
        HumanMessage(content="What is the weather in Asansol?")
    ]
    response = agent.invoke({"messages": messages})
    print(response["messages"][-1].content)


if __name__ == "__main__":
    main()

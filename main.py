from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    topic = "Walt Disney"
    summary_template = """Provide a summary and two interesting facts about {topic} in short paragraphs."""
    summary_prompt = PromptTemplate(template=summary_template, input_variables=["topic"])
    llm = ChatOpenAI(model_name="gpt-6-luna")
    # llm = ChatOllama(model="deepseek-r1:8b", temperature=0)
    chain = summary_prompt | llm
    response = chain.invoke(input={"topic": topic})
    print("Content:", response.content)
    # print("Tokens Used:", response.usage_metadata["total_tokens"])
    # print("Finish Reason:", response.response_metadata["finish_reason"])

if __name__ == "__main__":
    main()

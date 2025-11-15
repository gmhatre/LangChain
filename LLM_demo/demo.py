from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("AICREDITS_API_KEY")
client = ChatOpenAI(
    model="openai/gpt-6-luna", 
    base_url="https://aicredits.in/v1", 
    api_key=api_key
)

result = client.invoke("Explain living in Norway from Indian perspective")

print(result.content)

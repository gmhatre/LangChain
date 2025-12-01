import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

api_key = os.getenv("AICREDITS_API_KEY")
base_url = "https://aicredits.in/v1"
model = "openai/gpt-6-luna"

model = ChatOpenAI(
    api_key=api_key,
    base_url=base_url,
    model=model
)

chat_prompt = ChatPromptTemplate([
    ('system','You are a {role} expert'),
    ('human','Explain {topic} in 5 lines')
])

chain = chat_prompt | model

result = chain.invoke({'role':'Biology','topic':'Autophagy'})

print(result.content)

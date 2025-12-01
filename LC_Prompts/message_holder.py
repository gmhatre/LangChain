import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

api_key = os.getenv("AICREDITS_API_KEY")
base_url = "https://aicredits.in/v1"
model = "openai/gpt-6-luna"

model = ChatOpenAI(
    api_key=api_key,
    base_url=base_url,
    model=model
)
chat_history = []

with open(r"C:\Users\GAURAV\Desktop\LangChain\LC_Prompts\chat_history.txt") as f:
    chat_history.extend(f.readlines())

print(chat_history)

chat_tempalte = ChatPromptTemplate([
    ('system','You are a customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human','{query}')
])

chain = chat_tempalte | model

result = chain.invoke({
    'chat_history':chat_history,
    'query':'Where is my refund. Its almost 7days now'
})

print(result.content)


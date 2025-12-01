import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("AICREDITS_API_KEY")
base_url = "https://aicredits.in/v1"
model = "openai/gpt-6-luna"

client = ChatOpenAI(
    base_url=base_url,
    api_key=api_key,
    model=model
)

chat_history = [
    SystemMessage(content="You are a GM-GPT assistant")
]

while True:
    user_input = input("You: ")
    chat_history.append(HumanMessage(content=user_input))
    if user_input == "Exit":
        break
    result = client.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    print("AI: ",result.content)

print(chat_history)





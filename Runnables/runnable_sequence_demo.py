import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence

load_dotenv()
model_provider = "openai"
model = "Openai/gpt-6-luna"
base_url = "https://aicredits.in/v1"
api_key = os.getenv("AICREDITS_API_KEY")

model = init_chat_model(
    model_provider=model_provider,
    model=model,
    base_url=base_url,
    api_key=api_key
)

prompt = PromptTemplate(
    template="Write a joke on Black hole"
)

parser = StrOutputParser()

chain = RunnableSequence(prompt,model,parser)

print(chain.invoke({}))
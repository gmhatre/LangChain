import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model_provider = 'openai'
model = 'openai/gpt-6-luna'
base_url = "https://aicredits.in/v1"
api_key = os.getenv("AICREDITS_API_KEY")

llm = init_chat_model(
    model_provider=model_provider,
    model=model,
    base_url=base_url,
    api_key=api_key
)

parser = StrOutputParser()

loader = TextLoader('education.txt', encoding='utf-8')

docs = loader.load()

prompt = PromptTemplate(
    template="Give a summary for following text in 2 lines -> {text}",
    input_variables=['text']
)

chain = prompt | llm | parser

result  = chain.invoke({'text':docs[0].page_content})

print(result)
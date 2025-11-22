import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

api_key = os.getenv("AICREDITS_API_KEY")
base_url = "https://aicredits.in/v1"
model = "openai/gpt-6-luna"

client = ChatOpenAI(
    api_key=api_key,
    base_url=base_url,
    model=model
)

template1 = PromptTemplate(
    template="describe in 10 lines {topic}",
    input_variables= ['topic']
)

template2 = PromptTemplate(
    template="summarize the below explanation in 5 lines /n {text}",
    input_variables= ['text']
)

prompt1 = template1.invoke({'topic':'Explain langchain'})
result1 = client.invoke(prompt1)
prompt2 =  template2.invoke({'text': result1.content})
result2 = client.invoke(prompt2)
print(result2.content)

#using chains
parser = StrOutputParser()
chain = template1 | client | parser | template2 | client | parser

result = chain.invoke({'topic':'Explain langchain'})
print(result)
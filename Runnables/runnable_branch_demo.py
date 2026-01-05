import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough

load_dotenv()

model_provider = "openai"
model = "openai/gpt-6-luna"
base_url = "https://aicredits.in/v1"
api_key = os.getenv("AICREDITS_API_KEY")

llm = init_chat_model(
    model_provider=model_provider,
    model=model,
    base_url=base_url,
    api_key=api_key
)

parser = StrOutputParser()

email_prompt = PromptTemplate(
    template="Create a mail on the following topic -> {topic}",
    input_variables=['topic']
)

summarize_prompt = PromptTemplate(
    template="Shorten the following email to keep length less than 100 words \n {email}",
    input_variables=['email']
)

email_creation_chain = email_prompt | llm | parser

length_identification_chain =  RunnableBranch(
    (RunnableLambda(lambda x:len(x.split())>100), summarize_prompt | llm | parser ),
    RunnablePassthrough()
)

chain = email_creation_chain | length_identification_chain

user_input = input("What's the topic to generate email: ")

result = chain.invoke(user_input)

print(result)

b = result.split()
print(len(b))

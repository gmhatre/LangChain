import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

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

joke_prompt = PromptTemplate(
    template="Write a joke on the following topic -> {topic}",
    input_variables=['topic']
)

joke_generation_chain = joke_prompt | llm | parser

parallel_chain = {
    'joke': RunnablePassthrough(),
    'word_counting': RunnableLambda(lambda x: len(x.split()))
}

chain = joke_generation_chain | parallel_chain

user_input = input("Give topic for a Joke: ")

result = chain.invoke({'topic':user_input})

print(result)
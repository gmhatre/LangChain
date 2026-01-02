import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda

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
    template="Write a joke on folowing topic -> {topic}",
    input_variables=['topic']
)

joke_explanation_prompt = PromptTemplate(
    template="Explain the following joke -> {text}",
    input_variables=['text']
)

joke_generator_chain = joke_prompt | llm | parser

explanation_of_joke_chain = RunnableParallel({
    'joke' : RunnablePassthrough(),
    'explanation' : joke_explanation_prompt | llm | parser
})

formated_output = RunnableLambda(
    lambda x : (
        f"Below is the joke: \n {x['joke']} \n\n"
        f"Below is the explanation: \n {x['explanation']}"
    )
)

final_chain = joke_generator_chain | explanation_of_joke_chain | formated_output

user_input = input("What's the topic for the joke?: ")

result = final_chain.invoke({'topic':user_input})

print(result)
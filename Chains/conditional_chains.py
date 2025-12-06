import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

base_url="https://aicredits.in/v1"
api_key=os.getenv("AICREDITS_API_KEY")
model="openai/gpt-6-luna"

model = ChatOpenAI(
    base_url=base_url,
    api_key=api_key,
    model=model
)

str_parser = StrOutputParser()

class CustomerResponse(BaseModel):
    sentiment: Literal["Positive","Negative"] = Field(description="Provide sentiment for the given customer response")

pydantic_parser = PydanticOutputParser(pydantic_object=CustomerResponse)

sentiment_prompt = PromptTemplate(
    template= "For the following Customer response, analyze the sentiment \n {response} format instructions -> {format_instruction}",
    input_variables=['response'],
    partial_variables={'format_instruction': pydantic_parser.get_format_instructions()}
)

positive_prompt = PromptTemplate(
    template="create a reply to postive customer {response}",
    input_variables=['response']
)

negative_prompt = PromptTemplate(
     template="create a reply to negative customer {response}",
    input_variables=['response']
)

classification_chain = sentiment_prompt | model | pydantic_parser

response_chain = RunnableBranch(
    (lambda x:x.sentiment=='Positive', positive_prompt | model | str_parser),
    (lambda x:x.sentiment=='Negative', negative_prompt | model | str_parser),
    RunnableLambda(lambda x: "Could not find sentiment")
)

final_chain = classification_chain | response_chain

result = final_chain.invoke({'response':'the phone is good but display is bad but storage is good'})
print(result)



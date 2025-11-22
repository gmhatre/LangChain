import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

api_key = os.getenv("AICREDITS_API_KEY")
base_url = "https://aicredits.in/v1"
model = "openai/gpt-6-luna"

client = ChatOpenAI(
    api_key=api_key,
    base_url=base_url,
    model=model
)

class Person(BaseModel):
    name: str = Field(description='Name of the person')
    age: int = Field(gt=17, description='Age of the person')
    city: str = Field(description='City where the person lives')

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template='Nedd name, age and city for {place} person \n {format_instructions}',
    input_variables=['place'],
    partial_variables={'format_instructions':parser.get_format_instructions()}
)

chain = template | client | parser

result = chain.invoke({'place':'Sweden'})

print(result)

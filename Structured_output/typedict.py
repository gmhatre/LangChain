import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal

load_dotenv()

api_key = os.getenv("AICREDITS_API_KEY")
base_url = "https://aicredits.in/v1"
model = "openai/gpt-6-luna"

client = ChatOpenAI(
    api_key=api_key,
    base_url=base_url,
    model=model
)

class Review(TypedDict):
    key_themes: Annotated[list[str],"write Theme mentioned"]
    summary: Annotated[str,"Brief summary"]
    sentiment: Annotated[Literal["Positive","Neutral","Negative"],"return sentiment"]
    pros: Annotated[Optional[list[str]],"write down all pros"]
    cons: Annotated[Optional[list[str]],"write down all cons"]

structured_op = client.with_structured_output(Review)

result = structured_op.invoke("I am preparing for AI engineer interview and going to land 15LPA job in January")
print(result)


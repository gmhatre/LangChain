import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal, Optional

load_dotenv()

api_key = os.getenv("AICREDITS_API_KEY")
base_url = "https://aicredits.in/v1"
model = "openai/gpt-6-luna"

client = ChatOpenAI(
    api_key=api_key,
    base_url=base_url,
    model=model
)

class Review(BaseModel):
    key_themes: list[str] = Field(description="write Theme mentioned")
    summary: str = Field(description="Brief summary")
    sentiment: Literal["Positive","Neutral","Negative"] = Field(description="Brief summary")
    pros: Optional[list[str]] = Field(default=None,description="write down all pros")
    cons: Optional[list[str]] = Field(default=None,description="write down all pros")

structured_op = client.with_structured_output(Review)

result = structured_op.invoke("I am preparing for AI engineer interview and going to land 15LPA job in January")
print(result)


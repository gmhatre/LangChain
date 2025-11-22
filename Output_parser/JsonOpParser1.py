import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

api_key = os.getenv("AICREDITS_API_KEY")
base_url = "https://aicredits.in/v1"
model = "openai/gpt-6-luna"

client = ChatOpenAI(
    api_key=api_key,
    base_url=base_url,
    model=model
)

parser = JsonOutputParser()

template = PromptTemplate(
    template='give me age, city, gf of a {topic} \n {format_instructions}',
    input_variables=['topic'],
    partial_variables={'format_instructions':parser.get_format_instructions()}
)

# prompt = template.format()
# result = client.invoke(prompt)
# print(result.content)
# print("-------------")
# final_result = parser.parse(result.content)
# print(final_result)
# print("-------------")

chain = template | client | parser
result=chain.invoke({'topic':'batman'})
print(result)
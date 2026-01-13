from langchain_community.document_loaders import WebBaseLoader
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()

url = "https://www.flipkart.com/samsung-galaxy-book4-metal-intel-core-i5-13th-gen-1335u-16-gb-512-gb-ssd-windows-11-home-np750xgj-thin-light-laptop/p/itm1df5212efb9fc?pid=COMGZUYDGFJGHZR4&lid=LSTCOMGZUYDGFJGHZR4JPVIN2&marketplace=FLIPKART&q=samsung+galaxy+book4&store=6bo%2Fb5g&srno=s_1_1&otracker=AS_QueryStore_OrganicAutoSuggest_2_19_na_na_na&otracker1=AS_QueryStore_OrganicAutoSuggest_2_19_na_na_na&fm=Search&iid=2b3016a5-9122-4111-8b64-1355e8d3c492.COMGZUYDGFJGHZR4.SEARCH&ppt=sp&ppn=sp&ssid=e6yzsookjk0000001798021350167&qH=2e68ca2a86988079&ov_redirect=true"

loader = WebBaseLoader(url)

docs = loader.load()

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

prompt = PromptTemplate(
    template="Answer the question -> {question} from the below text \n {text}",
    input_variables=['question','text']
)

chain = prompt | llm | parser

user_query = "tell me if this laptop is suitable for AI projects from future perspective"

result = chain.invoke({'question':user_query, 'text':docs[0].page_content})

print(result)
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

load_dotenv()

model_provider = "openai"
model = "openai/gpt-5.6-luna"
base_url = "https://aicredits.in/v1"
api_key = os.getenv("AICREDITS_API_KEY")

llm = init_chat_model(
    model_provider=model_provider,
    model=model,
    base_url=base_url,
    api_key=api_key
)

twitter_prompt = PromptTemplate(
    template="Write a tweet on following topic -> {topic}",
    input_variables=['topic']
)

linkedin_prompt = PromptTemplate(
    template="Write a linkedin post on following topic -> {topic}",
    input_variables=['topic']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'twitter':twitter_prompt | llm | parser,
    'linkedin':linkedin_prompt | llm | parser
})

# merged_prompt = PromptTemplate(
#     template="Merge the {twitter} tweet and {linkedin} post separated by /n"
# )

separated_output = RunnableLambda(
    lambda x: (
        f"Below is the tweet for Twitter: \n{ x['twitter'] }\n\n"
        f"Below is the post for Linkedin: \n { x['linkedin'] }\n\n"
    )
)

# merged_chain = merged_prompt | llm | parser

final_chain = parallel_chain | separated_output

user_input = input("Topic for Twitter and Linkedin post: ")

result = final_chain.invoke({'topic':user_input})
print(result)

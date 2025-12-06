import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

api_key = os.getenv("AICREDITS_API_KEY")
base_url = "https://aicredits.in/v1"
model = "openai/gpt-6-luna"

model = ChatOpenAI(
    model=model,
    base_url=base_url,
    api_key=api_key
)
#notes prompt
prompt1 = PromptTemplate(
    template="Decribe the {topic} in 5 lines notes",
    input_variables=['topic']
)

#summary prompt
prompt2 = PromptTemplate(
    template="Create quiz type 5 mcq questions on {topic}",
    input_variables=['topic']
)

#to merge
prompt3 = PromptTemplate(
    template="merge both notes and quizes into single message \n notes->{notes} and quize->{quiz}"
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1 | model | parser,
    'quiz' : prompt2 | model | parser
})

merge_chain = prompt3 | model | parser

chain = parallel_chain | merge_chain

result = chain.invoke({'topic':'Event horizon'})

print(result)



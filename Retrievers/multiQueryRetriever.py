import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

load_dotenv()

model_provider = "openai"
model = "openai/gpt-6-luna"
embedding = "openai/text-embedding-3-small"
base_url = "https://aicredits.in/v1"
api_key = os.getenv("AICREDITS_API_KEY")

llm = init_chat_model(
    model=model,
    model_provider=model_provider,
    base_url=base_url,
    api_key=api_key
)

embedding_model = OpenAIEmbeddings(
    model=embedding,
    base_url=base_url,
    api_key=api_key
)

all_docs = [
    Document(page_content="Regular walking boosts heart health and can reduce symptoms of depression.", metadata={"source": "H1"}),
    Document(page_content="Consuming leafy greens and fruits helps detox the body and improve longevity.", metadata={"source": "H2"}),
    Document(page_content="Deep sleep is crucial for cellular repair and emotional regulation.", metadata={"source": "H3"}),
    Document(page_content="Mindfulness and controlled breathing lower cortisol and improve mental clarity.", metadata={"source": "H4"}),
    Document(page_content="Drinking sufficient water throughout the day helps maintain metabolism and energy.", metadata={"source": "H5"}),
    Document(page_content="The solar energy system in modern homes helps balance electricity demand.", metadata={"source": "I1"}),
    Document(page_content="Python balances readability with power, making it a popular system design language.", metadata={"source": "I2"}),
    Document(page_content="Photosynthesis enables plants to produce energy by converting sunlight.", metadata={"source": "I3"}),
    Document(page_content="The 2022 FIFA World Cup was held in Qatar and drew global energy and excitement.", metadata={"source": "I4"}),
    Document(page_content="Black holes bend spacetime and store immense gravitational energy.", metadata={"source": "I5"}),
]

vectorstore = FAISS.from_documents(
    documents=all_docs,
    embedding=embedding_model
)

similarity_retriever = vectorstore.as_retriever(
    search_type = 'similarity',
    search_kwargs = {'k':5}
)

multiquery_retriever = MultiQueryRetriever.from_llm(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={'k':5})
)

query = "how to improve emergy levels and maintain balance?"

similarity_results = similarity_retriever.invoke(query)
multiquery_results = multiquery_retriever.invoke(query)

for i, docs in enumerate(similarity_results):
    print(f"----result{i+1}----")
    print(docs.page_content)

print("="*50)

for i, docs in enumerate(multiquery_results):
    print(f"----result{i+1}----")
    print(docs.page_content)

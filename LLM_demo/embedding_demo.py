from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os
import sys
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

api_key = os.getenv("AICREDITS_API_KEY")
base_url = "https://api.aicredits.in/v1/"

embedding = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",  
    base_url=base_url,
    api_key=api_key
)

query = "tell me about boom boom"
documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query_embedding = embedding.embed_query(query)
doc_embedding = embedding.embed_documents(documents)

scores = cosine_similarity([query_embedding],doc_embedding)[0]

index, score  = sorted(list(enumerate(scores)), key=lambda x:x[1])[-1]

if score < 0.5:
    print("No similar results")
    sys.exit()

print(query)
print(documents[index])
print("Similarity score is:",score)
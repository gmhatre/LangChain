from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(
    file_path=r"C:\Users\GAURAV\Desktop\LangChain\Document_loaders\PyPDFLoader\sample.pdf"
)

docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 75
)

chunks = splitter.split_documents(docs)

print(f"Total pdf pages = {len(docs)} ")
print(f"Total chunks created = {len(chunks)}")

for i, chunk in enumerate(chunks):
    print(f"---chunk {i+1}---")
    print(chunk.page_content)
    print(chunk.metadata)
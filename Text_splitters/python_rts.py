from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_community.document_loaders import PyPDFLoader

text = r"""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(
    file_path="C:\Users\GAURAV\Desktop\LangChain\Document_loaders\PyPDFLoader\sample.pdf"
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
"""


splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size = 100,
    chunk_overlap = 20
)

chunks = splitter.split_text(text)

print(f"Total chunks created = {len(chunks)}")

for i, chunk in enumerate(chunks):
    print(f"---chunk {i+1}---")
    print(chunk)
 
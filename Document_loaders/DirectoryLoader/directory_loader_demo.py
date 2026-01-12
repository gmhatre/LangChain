from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader

pdf_loader = DirectoryLoader(
    path=r"C:\Users\GAURAV\Desktop\LangChain\Document_loaders\DirectoryLoader",
    glob="*.pdf",
    loader_cls= PyPDFLoader
)

txt_loader = DirectoryLoader(
    path=r"C:\Users\GAURAV\Desktop\LangChain\Document_loaders\DirectoryLoader",
    glob='*.txt',
    loader_cls=TextLoader,
    loader_kwargs={'encoding':'utf-8'}
)

# pdf_load = pdf_loader.load()
# txt_load = txt_loader.load()

# docs = pdf_load + txt_load

# print(len(docs))

pdf_load = pdf_loader.lazy_load()
txt_load = txt_loader.lazy_load()

for document in pdf_load:
    print(document.metadata)

for document in txt_load:
    print(document.metadata)




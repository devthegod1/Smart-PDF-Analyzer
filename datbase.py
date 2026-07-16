from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import MistralAIEmbeddings
# from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()
 
data=PyPDFLoader(r"C:\Users\dell\Desktop\ai\RAG_projects\Introduction to Machine Learning with Python ( PDFDrive.com )-min.pdf")
docs=data.load()

temp=ChatPromptTemplate(
    [
        ("system","you are a ai assistant that summarizes the pdf"),
        ("human","{data}")
    ]
)


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=10
    )

texts = text_splitter.split_documents(docs)


embeddings = MistralAIEmbeddings(
    model="mistral-embed"
)


vector_store = Chroma.from_documents(
    documents=texts,
    embedding=embeddings,
    persist_directory="chroma-db"  # Where to save data locally, remove if not necessary
)


prompt=temp.format_messages(data=docs[0].page_content)

model=ChatMistralAI(model="mistral-small-latest", temperature=0)


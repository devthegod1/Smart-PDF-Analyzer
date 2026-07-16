from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import TextLoader,PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings
load_dotenv()

embeddings = MistralAIEmbeddings(
    model="mistral-embed",
)

vector_store = Chroma(
    embedding_function=embeddings,
    persist_directory="chroma-db"  # Where to save data locally, remove if not necessary
)


retriever=vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)

temp=ChatPromptTemplate(
    [
        ("system","""you are a ai assistant.
         you use only data from the pdf to answer questions.
         if the answer in not present in the pdf,say : "i coold not find the answers in the pdf"
         """),
        ("human","""context :{context}
         question :{question}
         """)
    ]
)

model=ChatMistralAI(model="mistral-small-latest", temperature=0)

print("RAG system created successfully.")

print("press 0 to exit")

while True:
    query=input("YOU: ")
    if(query=="0"):
        break
    docs=retriever.invoke(query)
    context="\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt=temp.invoke(
        {
            "context":context,
            "question":query
        }
    )

    response=model.invoke(prompt)
    print(f"AI :{response.content}")
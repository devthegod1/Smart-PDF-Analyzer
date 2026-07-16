import os
import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(page_title="PDF RAG Assistant", page_icon="📚", layout="wide")
st.title("📚 Custom Book RAG Chatbot")
st.subheader("Powered by Mistral AI & ChromaDB")

# Set up local folder configuration
DB_DIR = "chroma-db"

# Initialize Mistral components
@st.cache_resource
def get_mistral_models():
    embeddings = MistralAIEmbeddings(model="mistral-embed")
    model = ChatMistralAI(model="mistral-small-latest", temperature=0)
    return embeddings, model

embeddings, model = get_mistral_models()

# Initialize Chat Prompt Template
chat_template = ChatPromptTemplate([
    ("system", """You are an AI assistant.
    You use ONLY data from the uploaded PDF to answer questions.
    If the answer is not present in the PDF, say: "I could not find the answers in the pdf" """),
    ("human", "context: {context}\n\nquestion: {question}")
])

# --- SIDEBAR: PDF UPLOADER & PROCESSING ---
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF book", type=["pdf"])
    
    if uploaded_file is not None:
        # Create temporary file to pass to PyPDFLoader
        temp_file_path = os.path.join(".", uploaded_file.name)
        
        # Check if we already processed this exact file to avoid reprocessing on rerun
        if "current_file" not in st.session_state or st.session_state.current_file != uploaded_file.name:
            with st.spinner("Processing PDF and building database..."):
                # Write file locally temporarily
                with open(temp_file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Load and split PDF text
                loader = PyPDFLoader(temp_file_path)
                docs = loader.load()
                
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=10)
                texts = text_splitter.split_documents(docs)
                
                # Create/Overwite the Chroma DB for the new book
                vector_store = Chroma.from_documents(
                    documents=texts,
                    embedding=embeddings,
                    persist_directory=DB_DIR
                )
                
                # Cleanup the temp file
                if os.path.exists(temp_file_path):
                    os.remove(temp_file_path)
                
                # Track state so we know database is ready
                st.session_state.db_ready = True
                st.session_state.current_file = uploaded_file.name
                st.success(f"Successfully indexed {uploaded_file.name}!")
    else:
        st.session_state.db_ready = False

# --- MAIN WORKSPACE: CHAT INTERFACE ---
# Initialize session state for conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display current chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle User Input
if query := st.chat_input("Ask a question about your uploaded book..."):
    # Check if database exists and a file is loaded
    if not st.session_state.get("db_ready", False):
        st.warning("Please upload a PDF document in the sidebar first before asking questions.")
    else:
        # 1. Display user message
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # 2. Setup the Retriever from the existing storage
        vector_store = Chroma(
            embedding_function=embeddings,
            persist_directory=DB_DIR
        )
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
        )

        # 3. Generate Answer
        with st.chat_message("assistant"):
            with st.spinner("Searching document for answers..."):
                # Retrieve document snippets
                docs = retriever.invoke(query)
                context = "\n\n".join([doc.page_content for doc in docs])
                
                # Generate final prompt and send to Mistral
                prompt_input = chat_template.invoke({"context": context, "question": query})
                response = model.invoke(prompt_input)
                
                # Display output
                st.markdown(response.content)
                
        # Save assistant message to state
        st.session_state.messages.append({"role": "assistant", "content": response.content})
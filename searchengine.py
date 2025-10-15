import streamlit as st
import os
import json
import hashlib
import tempfile
import io
from pathlib import Path
from dotenv import load_dotenv

# For TTS
from gtts import gTTS

# LangChain imports
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Embeddings setup
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# Paths
index_path = "faiss_index"
file_ids_path = "file_ids.json"

# Function to get file_id from file content
def get_file_id(file_content):
    return hashlib.md5(file_content).hexdigest()

# Functions for file_ids management
def load_file_ids():
    if os.path.exists(file_ids_path):
        with open(file_ids_path, 'r') as f:
            return set(json.load(f))
    return set()

def save_file_ids(file_ids_set):
    with open(file_ids_path, 'w') as f:
        json.dump(list(file_ids_set), f)

# Load or init vectorstore
@st.cache_resource
def load_vectorstore():
    if os.path.exists(index_path):
        return FAISS.load_local(
            index_path, embeddings, allow_dangerous_deserialization=True
        )
    else:
        return FAISS.from_texts(["dummy"], embeddings)

vs = load_vectorstore()
existing_file_ids = load_file_ids()

st.title("Knowledge-base Search Engine")

# Sidebar for LLM choice
llm_options = [
    "Gemini 2.5 Flash-Lite",
    "Gemini 2.5 Flash-Lite Preview",
    "Gemini 2.5 Flash",
    "Groq Cloud GPT-OSS 120B"
]
llm_choice = st.sidebar.selectbox("Choose LLM", llm_options)

# LLM setup based on choice
temperature = 0.3
max_tokens = 1000  # Assuming "kwargs=10" is a typo for max_tokens or similar

if "Groq" in llm_choice:
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=temperature,
        max_tokens=max_tokens
    )
else:
    model_map = {
        "Gemini 2.5 Flash-Lite": "gemini-2.5-flash-lite",
        "Gemini 2.5 Flash-Lite Preview": "gemini-2.5-flash-lite-preview",
        "Gemini 2.5 Flash": "gemini-2.5-flash"
    }
    model = model_map.get(llm_choice, "gemini-2.5-flash")
    llm = ChatGoogleGenerativeAI(
        model=model,
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=temperature,
        max_output_tokens=max_tokens
    )

# Initialize session state
if 'current_file_id' not in st.session_state:
    st.session_state.current_file_id = None
if 'current_pdf_name' not in st.session_state:
    st.session_state.current_pdf_name = None
if 'response' not in st.session_state:
    st.session_state.response = None
if 'source_label' not in st.session_state:
    st.session_state.source_label = None

# Show current PDF if set
if st.session_state.current_pdf_name:
    st.caption(f"PDF: {st.session_state.current_pdf_name}")

# PDF Upload and Ingestion
uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file is not None:
    file_content = uploaded_file.read()
    file_id = get_file_id(file_content)
    pdf_name = uploaded_file.name
    st.session_state.current_file_id = file_id
    st.session_state.current_pdf_name = pdf_name

    # Save to temp file for loader
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_content)
        tmp_path = tmp.name

    if file_id in existing_file_ids:
        st.info("Embeddings reused")
    else:
        try:
            # Load PDF
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()

            # Set source metadata
            for doc in docs:
                doc.metadata['source'] = pdf_name

            # Split into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            splits = text_splitter.split_documents(docs)

            # Add file_id to metadata
            for split in splits:
                split.metadata['file_id'] = file_id

            # Add to vectorstore
            vs.add_documents(splits)
            vs.save_local(index_path)

            # Update file_ids
            existing_file_ids.add(file_id)
            save_file_ids(existing_file_ids)

            st.success("Embeddings created")
        except Exception as e:
            st.error(f"Error during ingestion: {e}")
        finally:
            # Clean up temp file
            os.unlink(tmp_path)

# Query Input
# Note: For voice input (Mic), integrate a library like streamlit-webrtc or streamlit-speech-recognition
# for real-time audio capture and speech-to-text. For now, using text input.
query = st.text_input("Ask a query")

if st.button("Submit") and query:
    if vs is None:
        st.warning("No documents ingested yet. Response based on query alone.")
        context = ""
        source_label = "No sources"
        context_docs = []
    else:
        context_docs = []
        if st.session_state.current_file_id:
            # Try file-specific retrieval
            file_docs = vs.similarity_search(
                query,
                k=10,
                filter={"file_id": st.session_state.current_file_id}
            )
            if len(file_docs) > 0:
                context_docs = file_docs
                sources = list(set(d.metadata.get('source', 'unknown') for d in context_docs))
                source_label = f"Sources: {', '.join(sources)}"
            else:
                # Global search
                st.warning("No relevant content from uploaded PDF, using global search.")
                global_docs = vs.similarity_search(query, k=10)
                context_docs = global_docs
                sources = list(set(d.metadata.get('source', 'unknown') for d in context_docs))
                source_label = f"Sources: {', '.join(sources)}"
        else:
            # Global search
            context_docs = vs.similarity_search(query, k=10)
            sources = list(set(d.metadata.get('source', 'unknown') for d in context_docs))
            source_label = f"Sources: {', '.join(sources)}"

        # Prepare context
        context = "\n\n".join([doc.page_content for doc in context_docs])

    # LLM Chain
    prompt = ChatPromptTemplate.from_template(
        "Answer the question based on the following context. If the context doesn't help, say so.\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"
    )
    chain = prompt | llm | StrOutputParser()

    with st.spinner("Generating response..."):
        response = chain.invoke({"context": context, "question": query})

    # Store in session state
    st.session_state.response = response
    st.session_state.source_label = source_label

# Display response if available
if st.session_state.response is not None:
    st.subheader("Response:")
    st.write(st.session_state.response)
    st.info(st.session_state.source_label)

    col1, col2 = st.columns([3, 1])
    if col1.button("Speaker (TTS)"):
        try:
            tts = gTTS(text=st.session_state.response, lang='en')
            audio_bytes = io.BytesIO()
            tts.write_to_fp(audio_bytes)
            audio_bytes.seek(0)
            st.audio(audio_bytes, format="audio/mp3")
        except Exception as e:
            st.error(f"TTS Error: {e}")

    if col2.button("Clear"):
        st.session_state.response = None
        st.session_state.source_label = None
        st.rerun()
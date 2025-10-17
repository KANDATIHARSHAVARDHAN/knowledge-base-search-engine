# Knowledge-base-Search-Engine-RAG

# 🔍 Overview

The Knowledge Base Search Engine is an intelligent system powered by Retrieval-Augmented Generation (RAG). It enables users to upload custom documents (PDFs, text files, or datasets) and then ask questions related to their content. The system retrieves the most relevant chunks of information from the uploaded data and generates accurate, context-aware answers using Large Language Models (LLMs) such as Gemini 2.5 Flash or Groq GPT-OSS-120B through LangChain.


## 🚀 Features

✅ Upload your own documents as a private knowledge base  
✅ Automatic text chunking and embedding generation using Google Embedding Model  
✅ Store and retrieve document vectors with FAISS Vector Database  
✅ Query understanding and response generation using LLMs  
✅ Built with LangChain for modular pipeline control  
✅ Streamlit-based frontend for interactive search interface


## 🏗️ System Architecture
```
                         ┌──────────────────────────┐
                         │        START APP         │
                         └────────────┬─────────────┘
                                      │
                                      ▼
                  ┌───────────────────────────────────┐
                  │ Load environment variables (.env) │
                  └────────────────┬──────────────────┘
                                   │
                                   ▼
          ┌──────────────────────────────────────────────┐
          │ Initialize Embedding Model (Gemini Embedding)│
          └────────────────┬─────────────────────────────┘
                           │
                           ▼
        ┌───────────────────────────────────────────────┐
        │ Load / Create FAISS Vectorstore               │
        │ Load processed file IDs from JSON             │
        └────────────────┬──────────────────────────────┘
                         │
                         ▼
          ┌───────────────────────────────────────────────┐
          │ Display Streamlit UI                          │
          │  - Title: "Knowledge-base Search Engine"       │
          │  - Sidebar: Choose LLM Model                  │
          │  - Upload PDF Button                          │
          │  - Query Input Box                            │
          └────────────────┬──────────────────────────────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
  ┌────────────────────────────┐   ┌────────────────────────────┐
  │ If PDF Uploaded            │   │ If No PDF Uploaded          │
  │────────────────────────────│   │ Display message: "Upload..."│
  │ - Read file bytes          │   └────────────────────────────┘
  │ - Generate file_id (MD5)   │
  │ - Check if already exists  │
  └─────────────┬──────────────┘
                │
     ┌──────────┴───────────┐
     ▼                      ▼
┌────────────────┐   ┌───────────────────────────────┐
│ If Exists      │   │ If New File                   │
│────────────────│   │───────────────────────────────│
│ Reuse embeddings│   │ 1. Save PDF temporarily       │
│ Show info msg   │   │ 2. Load using PyPDFLoader     │
└────────────────┘   │ 3. Split text into chunks      │
                     │ 4. Add metadata (file_id,src)  │
                     │ 5. Create embeddings (Gemini)  │
                     │ 6. Add docs to FAISS store     │
                     │ 7. Save index + update JSON    │
                     │ 8. Delete temp file            │
                     └────────────────────────────────┘
                                      │
                                      ▼
                     ┌────────────────────────────────┐
                     │ Wait for user query input      │
                     └────────────────────────────────┘
                                      │
                                      ▼
                   ┌────────────────────────────────────┐
                   │ On "Submit" Button Click           │
                   └────────────────────────────────────┘
                                      │
                                      ▼
          ┌────────────────────────────────────────────────┐
          │ Perform Similarity Search on FAISS             │
          │   • Filter by current file_id (if uploaded)    │
          │   • Else search globally                       │
          │   • Retrieve top K (10) matching chunks        │
          │   • Combine as context text                    │
          └────────────────────────────────────────────────┘
                                      │
                                      ▼
           ┌──────────────────────────────────────────────────┐
           │ Create Prompt using LangChain ChatPromptTemplate │
           │ "Answer based on context. If none, say so."      │
           └──────────────────────────────────────────────────┘
                                      │
                                      ▼
               ┌────────────────────────────────────────┐
               │ Select LLM Based on User Choice         │
               │────────────────────────────────────────│
               │ - Gemini 2.5 Flash                     │
               │ - Gemini 2.5 Flash-Lite                │
               │ - Gemini 2.5 Flash-Lite Preview        │
               │ - Groq GPT-OSS 120B                    │
               └────────────────────────────────────────┘
                                      │
                                      ▼
              ┌──────────────────────────────────────────┐
              │ Invoke LLM Chain                         │
              │ Generate Answer with Context             │
              │ Store Response + Source in Session State │
              └──────────────────────────────────────────┘
                                      │
                                      ▼
            ┌────────────────────────────────────────────┐
            │ Display Response and Sources in Streamlit  │
            └────────────────────────────────────────────┘
                                      │
                        ┌─────────────┴─────────────┐
                        ▼                           ▼
       ┌────────────────────────────┐   ┌────────────────────────────┐
       │ On "Speaker" Button Click  │   │ On "Clear" Button Click    │
       │────────────────────────────│   │────────────────────────────│
       │ Convert response → Speech  │   │ Reset session variables    │
       │ using gTTS + Streamlit     │   │ Rerun Streamlit App        │
       └────────────────────────────┘   └────────────────────────────┘
                                      │
                                      ▼
                          ┌─────────────────────┐
                          │       END APP       │
                          └─────────────────────┘
```
## 🧠 How it Works (Step-by-Step)

1. **User Uploads a File** → PDF/TXT gets read and converted into raw text.
2. **Text Splitting** → The text is divided into manageable chunks for better embedding context.
3. **Embeddings Creation** → Each chunk is converted into a numerical vector using Google's embedding model.
4. **Vector Storage** → The FAISS database stores these embeddings for fast similarity search.
5. **User Asks a Query** → The query is embedded and compared against stored vectors to find similar chunks.
6. **RAG Pipeline** → The retrieved chunks + query are sent to the LLM for contextual answer generation.
7. **Response Delivery** → The final summarized answer is displayed to the user in Streamlit UI (optionally with TTS).

## 🧠 Tech Stack

### Frontend
- **Streamlit** — Interactive web interface for file upload, query input, and text-to-speech playback
- **gTTS (Google Text-to-Speech)** — Converts model responses into audible speech output

### Backend / Core Logic
- **LangChain Framework** — For chaining LLMs, embeddings, prompts, and vector databases
- **FAISS (Facebook AI Similarity Search)** — Vector database for storing and retrieving text embeddings efficiently
- **PyPDFLoader (LangChain Community)** — Loads and parses PDF content into text documents
- **RecursiveCharacterTextSplitter** — Splits documents into manageable text chunks for embedding creation

### LLMs (Large Language Models)
- **Google Gemini Models** via `langchain_google_genai`
  - `gemini-2.5-flash`
  - `gemini-2.5-flash-lite`
  - `gemini-2.5-flash-lite-preview`
- **Groq Cloud GPT-OSS 120B** via `langchain_groq`

### Embeddings
- **Google Generative AI Embeddings** (`models/text-embedding-004`) for converting text into high-dimensional vectors

### Environment & Utilities
- **dotenv** — Securely loads API keys from `.env` file
- **hashlib & JSON** — Used for file hashing and file ID management to avoid duplicate embeddings
- **tempfile / pathlib / io / os** — Handles file operations and temporary storage

### Storage
- **Local FAISS Index** — Saves embeddings persistently in `faiss_index/` directory
- **JSON File Storage** — Maintains `file_ids.json` to track uploaded PDFs and avoid redundant re-embedding

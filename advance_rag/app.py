import streamlit as st
import os
# Import necessary classes and configurations from the modified file
from advanced_rag_framework import AdvancedRAGPipeline, VECTOR_DB_PATH, GROQ_MODEL, GROQ_API_KEY
import shutil

# --- GLOBALS ---
PDF_TEMP_DIR = "temp_pdf_uploads"

# --- HELPER FUNCTIONS ---
@st.cache_resource
def get_advanced_rag_pipeline():
    """Initializes and caches the RAG pipeline."""
    # Ensure the API key is set before initializing
    if not GROQ_API_KEY:
        st.error("Please set the GROQ_API_KEY environment variable.")
        return None
    return AdvancedRAGPipeline()

def ingest_uploaded_files(rag_pipeline, uploaded_files):
    """Handles file saving and ingestion."""
    if os.path.exists(PDF_TEMP_DIR):
        shutil.rmtree(PDF_TEMP_DIR)
    os.makedirs(PDF_TEMP_DIR, exist_ok=True)

    pdf_paths = []
    for uploaded_file in uploaded_files:
        path = os.path.join(PDF_TEMP_DIR, uploaded_file.name)
        with open(path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        pdf_paths.append(path)

    rag_pipeline.ingest_documents(pdf_paths)
    
    st.session_state.ingestion_done = True
    shutil.rmtree(PDF_TEMP_DIR)

# --- STREAMLIT UI ---
st.set_page_config(page_title="Advanced Groq-Powered RAG Framework", layout="wide")
st.title("⚡ Groq-Powered Advanced RAG Chatbot")
st.caption(f"Powered by Groq ({GROQ_MODEL}), LangChain, ChromaDB, and FlashRank")

# Initialize session state for chat history and ingestion status
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ingestion_done" not in st.session_state:
    st.session_state.ingestion_done = os.path.exists(VECTOR_DB_PATH) and len(os.listdir(VECTOR_DB_PATH)) > 0

# --- SIDEBAR FOR CONFIGURATION AND INGESTION ---
with st.sidebar:
    st.header("1. Document Ingestion")
    
    if st.session_state.ingestion_done:
        st.success("✅ Vector Store Ready. You can start querying.")
        st.info("Upload new files to re-ingest the entire database.")
    
    # File Uploader
    uploaded_files = st.file_uploader(
        "Upload PDF documents for RAG knowledge base",
        type=["pdf"],
        accept_multiple_files=True
    )
    
    # Ingestion Button
    if st.button("Submit & Process Documents", disabled=not uploaded_files):
        with st.spinner("Processing documents..."):
            rag_pipeline = get_advanced_rag_pipeline()
            if rag_pipeline:
                ingest_uploaded_files(rag_pipeline, uploaded_files)
                st.success("🚀 Documents ingested and Groq RAG pipeline is ready!")
                st.session_state.ingestion_done = True 
                # st.experimental_rerun()  #this has been depricated
                st.rerun()
        
    st.markdown("---")
    st.header("2. Groq Status")
    if GROQ_API_KEY:
        st.success(f"Groq API Key detected. Model: **{GROQ_MODEL}**")
    else:
        st.error("GROQ_API_KEY environment variable is NOT set. Please set it to proceed.")


# --- MAIN CHAT INTERFACE ---

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Ask a question about the documents...", disabled=not st.session_state.ingestion_done):
    
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Process query with RAG pipeline
    with st.chat_message("assistant"):
        with st.spinner(f"Searching and generating answer with Groq ({GROQ_MODEL})..."):
            try:
                rag_pipeline = get_advanced_rag_pipeline()
                
                if rag_pipeline:
                    result = rag_pipeline.query(prompt)
                    
                    response_text = result["answer"]
                    sources = result["sources"]
                    
                    st.markdown(response_text)
                    
                    with st.expander("🔍 Sources Used"):
                        st.markdown(sources if sources else "No specific sources cited for this answer.")

                else:
                    response_text = "Pipeline initialization failed due to missing API key."
                    st.error(response_text)

            except Exception as e:
                response_text = f"An error occurred: {e}. Please check your Groq configuration and network connection."
                st.error(response_text)
    
    st.session_state.messages.append({"role": "assistant", "content": response_text})
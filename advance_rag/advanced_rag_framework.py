import os
from typing import List, Optional

# --- Groq Integration ---
from langchain_groq import ChatGroq
# ------------------------

# LangChain Imports for Core RAG
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document

# Open-Source Tool Integrations (Retriever/Embeddings/Vector Store)
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
# from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
# from langchain_community.retrievers import MultiQueryRetriever
from langchain_community.document_compressors import FlashrankRerank
# from langchain_core.retrievers import ContextualCompressionRetriever
# from langchain_core.retrievers import MultiQueryRetriever
from langchain_classic.retrievers import MultiQueryRetriever, ContextualCompressionRetriever
from dotenv import load_dotenv


# 1. Load environment variables from the .env file immediately
load_dotenv()

# --- CONFIGURATION ---
DATA_PATH = "data"
VECTOR_DB_PATH = "chroma_db_advanced"
# Updated to use Groq's model name
GROQ_MODEL = "llama-3.1-8b-instant" 
# Ensure GROQ_API_KEY is set as an environment variable or passed explicitly
# Get the key from the environment (loaded from .env)

# GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
# GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_KEY ="your_groq_api_key_here"  # Replace with your actual Groq API key or load from env
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K_RETRIEVE = 20  # Retrieve a high number for the Reranker
TOP_N_RERANK = 5     # Select the best 5 documents after reranking

class AdvancedRAGPipeline:
    def __init__(self):
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY environment variable not set.")
        
        # 1. Initialize Groq Chat Model (Replaces Ollama)
        self.llm = ChatGroq(
            model_name=GROQ_MODEL,
            groq_api_key=GROQ_API_KEY,
            temperature=0.0
        )
        
        # 2. Initialize Embeddings and Vector Store
        self.embeddings = HuggingFaceBgeEmbeddings(model_name=EMBEDDING_MODEL)
        self.vectorstore = self._init_vectorstore()
        self.retriever = self._init_advanced_retriever()

    def _init_vectorstore(self):
        """Initializes or loads the Chroma vector store."""
        # [No changes here, remains the same open-source ChromaDB logic]
        if os.path.exists(VECTOR_DB_PATH) and len(os.listdir(VECTOR_DB_PATH)) > 0:
            print("Loading existing ChromaDB...")
            return Chroma(
                persist_directory=VECTOR_DB_PATH,
                embedding_function=self.embeddings
            )
        else:
            print("ChromaDB not found. Create it by running `self.ingest_documents()`")
            return Chroma(
                embedding_function=self.embeddings
            )

    def ingest_documents(self, pdf_paths: List[str]):
        """
        Loads, splits, and embeds documents using structure-aware chunking.
        """
        # [No changes here, remains the same open-source chunking logic]
        all_documents = []
        for path in pdf_paths:
            print(f"Loading {path}...")
            loader = PyPDFLoader(path)
            all_documents.extend(loader.load())

        # Structure-Aware Recursive Splitting
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""] 
        )
        
        chunks = text_splitter.split_documents(all_documents)
        
        # Add to Vector Store
        print(f"Creating vector store with {len(chunks)} chunks...")
        self.vectorstore = Chroma.from_documents(
            chunks,
            self.embeddings,
            persist_directory=VECTOR_DB_PATH
        )
        self.vectorstore.persist()
        print("Ingestion complete and database persisted.")
        
        self.retriever = self._init_advanced_retriever()
        
    def _init_advanced_retriever(self):
        """
        Configures Multi-Query Retrieval and FlashRank Reranking.
        """
        # 1. Base Retriever
        base_retriever = self.vectorstore.as_retriever(search_kwargs={"k": TOP_K_RETRIEVE})

        # 2. Multi-Query Retriever (Uses the Groq LLM to generate queries)
        # Groq's high speed is beneficial here for generating the 3-5 sub-queries quickly!
        multi_query_retriever = MultiQueryRetriever.from_llm(
            retriever=base_retriever,
            llm=self.llm, # This LLM is now ChatGroq
            parser_key="lines" 
        )
        
        # 3. Reranker (FlashRank is still open-source and free)
        reranker = FlashrankRerank(top_n=TOP_N_RERANK) 
        
        # 4. Contextual Compression Retriever
        compressed_retriever = ContextualCompressionRetriever(
            base_compressor=reranker, 
            base_retriever=multi_query_retriever
        )
        # 
        
        return compressed_retriever

    def query(self, question: str) -> dict:
        """
        Runs the RAG chain and returns the answer and sources.
        """
        # RAG Prompt Template for Generation
        RAG_PROMPT = ChatPromptTemplate.from_messages([
            ("system", "You are an expert AI engineer assistant. Answer the user's question only based on the provided context. If the answer is not in the context, state clearly 'I could not find the answer in the documents.' \n\nContext:\n{context}"),
            ("human", "{input}"),
        ])

        # Define the document combining chain
        document_chain = create_stuff_documents_chain(self.llm, RAG_PROMPT)
        
        # Define the full retrieval chain
        rag_chain = create_retrieval_chain(self.retriever, document_chain)
        
        # Invoke the chain
        response = rag_chain.invoke({"input": question})
        
        # Extract sources
        sources = "\n".join(
            [f"- {doc.metadata.get('source', 'Unknown Source')} (Page {doc.metadata.get('page', 'N/A')})" 
             for doc in response.get("context", [])]
        )
        
        return {
            "answer": response["answer"],
            "sources": sources,
            "context_docs": response.get("context", [])
        }
    
if __name__ == "__main__":
    # Example ingestion run (make sure to create a `data` folder with a PDF)
    # The instantiation logic remains the same, but the underlying LLM is Groq
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"Created '{DATA_PATH}' directory. Place your PDF documents inside.")
    
    # Initialize the pipeline
    adv_rag = AdvancedRAGPipeline()
    
    # Check if a PDF exists for initial ingestion
    pdf_files = [os.path.join(DATA_PATH, f) for f in os.listdir(DATA_PATH) if f.endswith(".pdf")]
    
    if pdf_files and not os.path.exists(VECTOR_DB_PATH):
        adv_rag.ingest_documents(pdf_files)
    elif not pdf_files and not os.path.exists(VECTOR_DB_PATH):
        print("No PDF files found in 'data/' folder. Please add some and re-run.")

    # Example query
    if os.path.exists(VECTOR_DB_PATH):
        print("-" * 50)
        print(f"Querying using Advanced RAG (LLM: {GROQ_MODEL})")
        
        test_query = "What are the latest advancements in LLM technology?"
        result = adv_rag.query(test_query)

        print(f"\nQuestion: {test_query}")
        print(f"\nAnswer: {result['answer']}")
        print(f"\nSources:\n{result['sources']}")
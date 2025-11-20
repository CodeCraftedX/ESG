"""
Medical PDF RAG API - Orchestrator
Uses existing components to build a RAG system for medical documents
"""
import os
import logging
from typing import List, Optional
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# LangChain core imports
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Local component imports
from src.components.loader import DataLoader
from src.components.transformer import Transformer
from src.components.chroma_ops import ChromaOps

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
COLLECTION_NAME = "medical-rag"
UPLOAD_DIR = Path("media")
UPLOAD_DIR.mkdir(exist_ok=True)

# Global state
class AppState:
    """Application state container"""
    vectorstore: Optional[Chroma] = None
    embeddings: Optional[OpenAIEmbeddings] = None
    llm: Optional[ChatOpenAI] = None
    chroma_ops: ChromaOps = ChromaOps()
    transformer: Transformer = Transformer()

    @property
    def is_initialized(self) -> bool:
        return self.vectorstore is not None and self.embeddings is not None

app_state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize RAG system on startup"""
    logger.info("🚀 Starting Medical PDF RAG API...")

    # Check OpenAI API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.warning("⚠️  No OpenAI API key found. Set OPENAI_API_KEY environment variable.")
        logger.warning("API will start but queries will fail without a valid key.")
    else:
        logger.info("✓ OpenAI API key configured")

    try:
        # Initialize embeddings
        app_state.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            dimensions=512
        )
        logger.info("✓ Embeddings initialized")

        # Initialize LLM
        app_state.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0.3
        )
        logger.info("✓ LLM initialized")

        # Try to connect to ChromaDB
        chroma_host = os.getenv("chroma_client_host", "localhost")
        chroma_port = int(os.getenv("chroma_client_port", "8000"))

        # Set environment for ChromaOps
        os.environ['chroma_client_host'] = chroma_host
        os.environ['chroma_client_port'] = str(chroma_port)

        try:
            # For remote ChromaDB, use client_settings parameter instead of client
            from chromadb.config import Settings

            app_state.vectorstore = Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=app_state.embeddings,
                client_settings=Settings(
                    chroma_api_impl="chromadb.api.fastapi.FastAPI",
                    chroma_server_host=chroma_host,
                    chroma_server_http_port=chroma_port,
                )
            )

            # Get document count
            doc_count = app_state.vectorstore._collection.count()
            logger.info(f"✓ Connected to ChromaDB at {chroma_host}:{chroma_port}")
            logger.info(f"✓ Collection '{COLLECTION_NAME}' has {doc_count} documents")

        except Exception as e:
            logger.warning(f"⚠️  Could not connect to ChromaDB: {e}")
            logger.warning("Using in-memory vector store instead")

            # Fallback to in-memory vectorstore
            app_state.vectorstore = Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=app_state.embeddings
            )

        logger.info("✓ RAG system initialized successfully!")

    except Exception as e:
        logger.error(f"❌ Failed to initialize RAG system: {e}")
        logger.error("API will start but may not function properly")

    yield

    logger.info("Shutting down RAG system...")


# Initialize FastAPI app
app = FastAPI(
    title="Medical PDF RAG API",
    description="A RAG API for querying medical PDF documents using ChromaDB and OpenAI",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models
class QueryRequest(BaseModel):
    """Request model for query endpoint"""
    question: str = Field(..., description="The question to ask about the medical documents")
    k: Optional[int] = Field(7, description="Number of documents to retrieve", ge=1, le=20)


class Source(BaseModel):
    """Source document model"""
    content: str
    page: Optional[int] = None
    source: Optional[str] = None


class QueryResponse(BaseModel):
    """Response model for query endpoint"""
    answer: str
    sources: List[Source]
    question: str


class StatusResponse(BaseModel):
    """Response model for status endpoint"""
    status: str
    collection_name: str
    document_count: int
    vectorstore_initialized: bool
    embeddings_initialized: bool
    llm_initialized: bool
    api_key_configured: bool


class UploadResponse(BaseModel):
    """Response model for upload endpoint"""
    message: str
    filename: str
    chunks_added: int
    pages_processed: int


# Helper functions
def get_document_count() -> int:
    """Get the number of documents in the vector store"""
    try:
        if app_state.vectorstore is None:
            return 0

        # Try to get from collection
        collection = app_state.chroma_ops.get_collection(
            collection_name=COLLECTION_NAME
        )

        if collection:
            return collection.count()
        return 0
    except:
        # Fallback: try to query the vectorstore
        try:
            results = app_state.vectorstore.similarity_search("test", k=1)
            return len(results) if results else 0
        except:
            return 0


def check_api_key() -> bool:
    """Check if OpenAI API key is configured"""
    api_key = os.getenv("OPENAI_API_KEY")
    return bool(api_key and len(api_key) > 0)


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Medical PDF RAG API",
        "version": "1.0.0",
        "description": "Query medical PDF documents using RAG (Retrieval-Augmented Generation)",
        "endpoints": {
            "GET /": "API information",
            "GET /status": "System health and statistics",
            "GET /docs": "Interactive API documentation",
            "POST /query": "Ask questions about uploaded documents",
            "POST /upload": "Upload a medical PDF document",
            "POST /reset": "Clear all documents from the system"
        },
        "system": {
            "initialized": app_state.is_initialized,
            "documents": get_document_count()
        }
    }


@app.get("/status", response_model=StatusResponse)
async def get_status():
    """Get detailed system status"""
    try:
        doc_count = get_document_count()
        api_key_ok = check_api_key()

        status = "healthy" if (app_state.is_initialized and api_key_ok) else "degraded"
        if not app_state.is_initialized:
            status = "not_initialized"
        elif not api_key_ok:
            status = "needs_api_key"

        return StatusResponse(
            status=status,
            collection_name=COLLECTION_NAME,
            document_count=doc_count,
            vectorstore_initialized=app_state.vectorstore is not None,
            embeddings_initialized=app_state.embeddings is not None,
            llm_initialized=app_state.llm is not None,
            api_key_configured=api_key_ok
        )
    except Exception as e:
        logger.error(f"Error getting status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query the medical documents with a question.

    This endpoint:
    1. Retrieves relevant document chunks using semantic search
    2. Uses GPT-3.5-turbo to generate an answer based on the context
    3. Returns the answer along with source documents
    """
    # Check system initialization
    if not app_state.is_initialized:
        raise HTTPException(
            status_code=503,
            detail="RAG system not fully initialized. Check /status endpoint for details."
        )

    # Check API key
    if not check_api_key():
        raise HTTPException(
            status_code=401,
            detail="OpenAI API key not configured. Set OPENAI_API_KEY environment variable."
        )

    try:
        logger.info(f"Processing query: {request.question}")

        # Create retriever using MMR (Maximum Marginal Relevance)
        retriever = app_state.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": request.k, "lambda_mult": 0.4}
        )

        # Retrieve relevant documents
        docs = retriever.invoke(request.question)
        logger.info(f"Retrieved {len(docs)} documents")

        # Format context from retrieved documents
        context = "\n\n".join([
            f"[Document {i+1}]:\n{doc.page_content}"
            for i, doc in enumerate(docs)
        ])

        # Create prompt template
        template = """You are a helpful medical assistant that answers questions based on provided documents.

Context from medical documents:
{context}

Question: {question}

Instructions:
- Answer based ONLY on the context provided above
- If the answer is not in the context, say "I don't have enough information to answer this question"
- Be precise and cite specific details from the documents
- Use medical terminology appropriately

Answer:"""

        prompt = ChatPromptTemplate.from_template(template)

        # Create chain: prompt -> llm -> parser
        chain = prompt | app_state.llm | StrOutputParser()

        # Get answer
        logger.info("Generating answer with LLM...")
        answer = chain.invoke({
            "context": context,
            "question": request.question
        })

        # Extract sources with metadata
        sources = []
        for doc in docs[:request.k]:
            sources.append(Source(
                content=doc.page_content[:500],  # Limit to 500 chars
                page=doc.metadata.get("page"),
                source=doc.metadata.get("source", doc.metadata.get("file_path", "unknown"))
            ))

        logger.info("Query completed successfully")

        return QueryResponse(
            answer=answer,
            sources=sources,
            question=request.question
        )

    except Exception as e:
        logger.error(f"Error processing query: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload and process a medical PDF document.

    This endpoint:
    1. Validates the PDF file
    2. Extracts text from all pages
    3. Splits text into chunks
    4. Generates embeddings
    5. Stores in vector database
    """
    # Validate file type
    if not file.filename.endswith('.pdf'):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are accepted. Please upload a .pdf file."
        )

    # Check system initialization
    if not app_state.is_initialized:
        raise HTTPException(
            status_code=503,
            detail="RAG system not initialized. Check logs for details."
        )

    # Check API key
    if not check_api_key():
        raise HTTPException(
            status_code=401,
            detail="OpenAI API key not configured. Set OPENAI_API_KEY environment variable."
        )

    try:
        logger.info(f"Processing upload: {file.filename}")

        # Save uploaded file
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        logger.info(f"Saved file to {file_path}")

        # Load PDF using DataLoader component
        loader = DataLoader()
        documents = loader.load_documents(file=str(file_path), filetype='.pdf')
        logger.info(f"Loaded {len(documents)} pages from PDF")

        # Split documents using RecursiveCharacterTextSplitter directly
        text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name='cl100k_base',
            chunk_size=500,
            chunk_overlap=50,
            disallowed_special="all",
        )
        splits = text_splitter.split_documents(documents)
        logger.info(f"Split into {len(splits)} chunks")

        # Add to vectorstore
        app_state.vectorstore.add_documents(splits)
        logger.info(f"Added {len(splits)} chunks to vector store")

        return UploadResponse(
            message="PDF uploaded and processed successfully",
            filename=file.filename,
            chunks_added=len(splits),
            pages_processed=len(documents)
        )

    except Exception as e:
        logger.error(f"Error uploading file: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error uploading file: {str(e)}"
        )


@app.post("/reset")
async def reset_system():
    """
    Reset the system by clearing all documents from the vector store.

    This is useful for:
    - Starting fresh with new documents
    - Clearing test data
    - Troubleshooting
    """
    try:
        logger.info("Resetting system...")

        # Delete the collection
        try:
            app_state.chroma_ops.delete_collection(collection_name=COLLECTION_NAME)
            logger.info("Deleted existing collection")
        except Exception as e:
            logger.warning(f"Could not delete collection: {e}")

        # Recreate vectorstore
        if app_state.embeddings:
            try:
                # Recreate remote vectorstore using same settings
                from chromadb.config import Settings
                chroma_host = os.getenv("chroma_client_host", "localhost")
                chroma_port = int(os.getenv("chroma_client_port", "8000"))

                app_state.vectorstore = Chroma(
                    collection_name=COLLECTION_NAME,
                    embedding_function=app_state.embeddings,
                    client_settings=Settings(
                        chroma_api_impl="chromadb.api.fastapi.FastAPI",
                        chroma_server_host=chroma_host,
                        chroma_server_http_port=chroma_port,
                    )
                )
                logger.info("Recreated empty vector store")
            except:
                # Fallback to in-memory
                app_state.vectorstore = Chroma(
                    collection_name=COLLECTION_NAME,
                    embedding_function=app_state.embeddings
                )
                logger.info("Recreated in-memory vector store")

        logger.info("✓ System reset successfully")

        return {
            "message": "System reset successfully",
            "collection_name": COLLECTION_NAME,
            "document_count": 0,
            "status": "ready"
        }

    except Exception as e:
        logger.error(f"Error resetting system: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error resetting system: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8080,
        log_level="info"
    )

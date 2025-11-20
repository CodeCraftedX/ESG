"""
Simplified RAG Pipeline for Medical PDFs
This pipeline processes medical PDF documents and sets up a RAG system
"""
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.components.loader import DataLoader
from src.components.embedder import generate_embeddings
from src.components.chroma_ops import get_or_create_collection, reset_chroma
from src.components.retrieve import get_retriever
from src.components.chain import get_conversational_chain
from src.components.transformer import get_text_splitter

from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI


def process_medical_pdf(
    pdf_path: str,
    collection_name: str = "medical-rag",
    reset: bool = False
):
    """
    Process a medical PDF and set up RAG system

    Args:
        pdf_path: Path to the medical PDF
        collection_name: Name of the Chroma collection
        reset: Whether to reset the collection before adding documents
    """
    print(f"\n{'='*60}")
    print("MEDICAL PDF RAG PIPELINE")
    print(f"{'='*60}\n")

    # Step 1: Load PDF
    print(f"Step 1: Loading PDF from {pdf_path}")
    loader = DataLoader()
    documents = loader.load_data(pdf_path)
    print(f"✓ Loaded {len(documents)} pages from PDF")

    # Step 2: Clean and split documents
    print("\nStep 2: Splitting documents into chunks")
    text_splitter = get_text_splitter(
        splitter_type="recursive_token",
        chunk_size=500,  # 500 tokens per chunk
        chunk_overlap=50  # 50 token overlap
    )
    splits = text_splitter.split_documents(documents)
    print(f"✓ Created {len(splits)} chunks")

    # Display sample chunk
    if splits:
        print(f"\nSample chunk (first 200 chars):")
        print(f"  {splits[0].page_content[:200]}...")

    # Step 3: Generate embeddings and store in Chroma
    print("\nStep 3: Generating embeddings and storing in Chroma")

    chroma_host = os.getenv("chroma_client_host", "localhost")
    chroma_port = int(os.getenv("chroma_client_port", "8000"))

    print(f"  Connecting to Chroma at {chroma_host}:{chroma_port}")

    # Reset collection if requested
    if reset:
        print(f"  Resetting collection '{collection_name}'")
        from chromadb import HttpClient
        client = HttpClient(host=chroma_host, port=chroma_port)
        try:
            client.delete_collection(collection_name)
            print("  ✓ Collection reset")
        except:
            print("  ✓ Collection didn't exist")

    # Create or get collection
    collection = get_or_create_collection(
        client_host=chroma_host,
        client_port=chroma_port,
        collection_name=collection_name
    )

    # Generate embeddings
    embedding_function = generate_embeddings()

    # Create vectorstore and add documents
    vectorstore = Chroma(
        client=collection._client,
        collection_name=collection_name,
        embedding_function=embedding_function
    )

    # Add documents in batches
    batch_size = 100
    for i in range(0, len(splits), batch_size):
        batch = splits[i:i + batch_size]
        vectorstore.add_documents(batch)
        print(f"  Added batch {i//batch_size + 1}/{(len(splits) + batch_size - 1)//batch_size}")

    print(f"✓ Stored {len(splits)} chunks in Chroma collection '{collection_name}'")

    # Step 4: Set up retriever
    print("\nStep 4: Setting up retriever")
    retriever = get_retriever(
        vectorstore=vectorstore,
        retriever_type="mmr",
        k=7,
        lambda_mult=0.4
    )
    print("✓ Retriever configured (MMR, k=7)")

    # Step 5: Set up LLM and chain
    print("\nStep 5: Setting up LLM and conversational chain")
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.3,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )

    qa_chain = get_conversational_chain(
        retriever=retriever,
        llm=llm,
        memory_type="buffer"
    )
    print("✓ Conversational chain ready")

    # Step 6: Test with sample query
    print("\n" + "="*60)
    print("TESTING RAG SYSTEM")
    print("="*60 + "\n")

    test_questions = [
        "What is this document about?",
        "What are the main topics covered?",
    ]

    for i, question in enumerate(test_questions, 1):
        print(f"\nTest Query {i}: {question}")
        print("-" * 60)

        result = qa_chain.invoke({"question": question})

        print(f"Answer: {result['answer']}\n")

        if "source_documents" in result and result["source_documents"]:
            print(f"Sources ({len(result['source_documents'])} documents):")
            for j, doc in enumerate(result["source_documents"][:3], 1):
                print(f"  {j}. Page {doc.metadata.get('page', 'N/A')}: {doc.page_content[:100]}...")

    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60 + "\n")

    return vectorstore, retriever, qa_chain


def interactive_query(qa_chain):
    """
    Interactive query loop for testing
    """
    print("\n" + "="*60)
    print("INTERACTIVE MODE (type 'quit' to exit)")
    print("="*60 + "\n")

    while True:
        question = input("\nYour question: ").strip()

        if question.lower() in ['quit', 'exit', 'q']:
            print("Exiting...")
            break

        if not question:
            continue

        print("\nProcessing...")
        result = qa_chain.invoke({"question": question})

        print(f"\nAnswer: {result['answer']}\n")

        if "source_documents" in result and result["source_documents"]:
            print(f"Sources ({len(result['source_documents'])} documents):")
            for i, doc in enumerate(result["source_documents"][:3], 1):
                print(f"  {i}. Page {doc.metadata.get('page', 'N/A')}: {doc.page_content[:150]}...")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process medical PDF with RAG pipeline")
    parser.add_argument(
        "--pdf",
        type=str,
        default="media/medical_sample.pdf",
        help="Path to medical PDF"
    )
    parser.add_argument(
        "--collection",
        type=str,
        default="medical-rag",
        help="Chroma collection name"
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset collection before processing"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enable interactive query mode"
    )

    args = parser.parse_args()

    # Check if PDF exists
    if not os.path.exists(args.pdf):
        print(f"Error: PDF not found at {args.pdf}")
        print("Please provide a valid PDF path using --pdf argument")
        sys.exit(1)

    # Process PDF
    vectorstore, retriever, qa_chain = process_medical_pdf(
        pdf_path=args.pdf,
        collection_name=args.collection,
        reset=args.reset
    )

    # Interactive mode
    if args.interactive:
        interactive_query(qa_chain)

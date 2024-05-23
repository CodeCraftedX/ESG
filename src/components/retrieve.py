
from langchain.schema import BaseRetriever, Document
from langchain_community.vectorstores.chroma import Chroma
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import EmbeddingsFilter
from langchain_openai import OpenAIEmbeddings
from .embedd import Embedder
from langchain.retrievers import EnsembleRetriever
from langchain_core.runnables import ConfigurableField
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain_openai import ChatOpenAI
from langchain.retrievers import ParentDocumentRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.query_constructor.schema import AttributeInfo
from typing import List
import chromadb

class Retriever:
    """
    Contains different retrieving methods
    """
    @staticmethod
    def retrieve(
        self,
        chroma_client: chromadb.Client,
        collection_name: str,
        embeddings = OpenAIEmbeddings(),
        use_compression: bool = False,
        
    ) -> BaseRetriever:
        """
        A vectorstore Baseretriever with efficient compression : EmbeddigsFilter   
        """
        # ---- The most important PIECE so far ----
        vectorstore = Chroma(
            client= chroma_client,
            collection_name=collection_name,
            embedding_function=embeddings
        )
        
        chroma_retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 7,
                "lambda_mult": 0.4,
                "include_metadata": True
            }
        )

        # if compression mechanism is not specified then return the retriever
        # otherwise, use EmbeddingsFilter as compression mechanism
        if not use_compression:
            return chroma_retriever
        else:
            embeddings_filter = EmbeddingsFilter(embeddings=embeddings, similarity_threshold=0.2)
            return ContextualCompressionRetriever(base_compressor=embeddings_filter, base_retriever=chroma_retriever)

    @staticmethod
    def self_query_retriever(
        self,
        collection_name: str,
        chroma_client: chromadb.Client,
        document_content_description: str,
        metadata_field_info: List[AttributeInfo],
        embeddings = OpenAIEmbeddings(),
    ) -> BaseRetriever:
        """
        Self Query retriever is used which retrieve the documents first on Metadata then return return the document 
        """
        vectorstore = Chroma(
            client= chroma_client,
            collection_name=collection_name,
            embedding_function=embeddings
        )
        
        return SelfQueryRetriever.from_llm(
            llm=ChatOpenAI(temperature=0),
            vectorstore=vectorstore,
            enable_limit=True, # limit the fetch of the documents upto k docs
            document_contents=document_content_description,
            metadata_field_info=metadata_field_info,
        )

    @staticmethod
    def parent_child_retriever(
        self,
        store,
        chroma_client: chromadb.Client,
        collection_name: str,
        embeddings = OpenAIEmbeddings(),
    ) -> BaseRetriever:
        """
        ParentDocumentRetriever first fetch on small documents then return the parent docs.
        retriever.add_documents(docs) # should be used to add documents on VectorDB
        """
        vectorstore = Chroma(
            client= chroma_client,
            collection_name=collection_name,
            embedding_function=embeddings
        )
        
        chroma_retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 7,
                "lambda_mult": 0.4,
                "include_metadata": True
            }
        )
        
        # This text splitter is used to create the parent documents
        # This will convert the very large documents into multiple sub parents 
        # with upto 2000 words
        parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
        child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)

        # The storage layer for the parent documents
        store = store
        
        return ParentDocumentRetriever(
            vectorstore=vectorstore,
            docstore=store,
            child_splitter=child_splitter,
            parent_splitter=parent_splitter
        )
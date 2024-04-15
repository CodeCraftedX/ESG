
from langchain.schema import BaseRetriever, Document
from langchain_community.vectorstores.chroma import Chroma
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import EmbeddingsFilter
from langchain_openai import OpenAIEmbeddings
from .embedd import Embedder

class Retriever:
    """
    Contains different retrieving methods
    """
    def retrieve(
        self,
        chroma_client,
        use_compression: bool = False,
        embeddings = OpenAIEmbeddings()
        
    ) -> BaseRetriever:

        """
        A vectorstore Baseretriever with efficient compression : EmbeddigsFilter   
        """
        # ---- The most important PIECE so far ----
        vectorstore = Chroma(
            client= chroma_client,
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


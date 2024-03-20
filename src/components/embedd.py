import chromadb.utils.embedding_functions as embedding_functions
import os

class Embedder:
    """
    Contains different embedding generation methods
    """
    
    def openai_embedding_function(
            self,
            api_key : str = os.environ.get('openai_api_key'),
            model_name : str ='text-embedding-3-small'
        ) -> embedding_functions.OpenAIEmbeddingFunction:
        """
        Returns an OpenAI embedding function against the passed arguments from 
        Chromadb built-in utils to support embedding generation using chromadb wrapper for OpenAI embeddings.
        
        params:
            api_key : default value gets the openai key as set in the .env file.
            model_name : defaults to openai's text-embedding-3-small model.
        """
        embeding_func = embedding_functions.OpenAIEmbeddingFunction(
            api_key=api_key,
            model_name=model_name
        )
        return embeding_func

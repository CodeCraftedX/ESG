import chromadb.utils.embedding_functions as embedding_functions
from dotenv import load_dotenv
import os

# __import__('pysqlite3')
# import sys
# sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

# load env vars
load_dotenv()

class Embedder:
    """
    Contains different embedding generation methods
    """
    
    def openai_embedding_function(
            self,
            open_api_key : str | None = None,
            model_name : str ='text-embedding-3-small'
        ) -> embedding_functions.OpenAIEmbeddingFunction:
        """
        Returns an OpenAI embedding function against the passed arguments from 
        Chromadb built-in utils to support embedding generation using chromadb wrapper for OpenAI embeddings.
        
        params:
            api_key : If not pased, gets the openai key as set in the .env file.
            model_name : defaults to openai's text-embedding-3-small model.
        """
        # if api key is passed i.e. not None, then use it, else, load the one set in .env file
        if open_api_key:
            embeding_func = embedding_functions.OpenAIEmbeddingFunction(
                api_key=open_api_key,
                model_name=model_name
            )    
        else:
            embeding_func = embedding_functions.OpenAIEmbeddingFunction(
                api_key=os.environ.get('OPENAI_API_KEY'),
                model_name=model_name
            )
        return embeding_func

__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from typing_extensions import List
from langchain.docstore.document import Document
import openai
import os

# load env vars
load_dotenv()

class Embedder:
    """
    Contains different embedding generation methods
    """
    
    def chroma_openai_embedding_function(
            self,
            open_api_key: str | None = None,
            model_name: str ='text-embedding-3-small'
        ) -> embedding_functions.OpenAIEmbeddingFunction:
        """
        Returns an OpenAI embedding function against the passed arguments from 
        Chromadb built-in utils to support embedding generation using chromadb wrapper for OpenAI embeddings.
        params:
            api_key: openai api key.
            model_name: defaults to openai's text-embedding-3-small model.
        """
        # if api key is passed i.e. not None, then use it, else, load the one set in .env file
        if open_api_key:
            embeding_func = embedding_functions.OpenAIEmbeddingFunction(
                api_key=open_api_key,
                model_name=model_name
            )
            return embeding_func    
        else:
            open_api_key_os = os.environ.get("OPENAI_API_KEY")
            if open_api_key_os is None:
                return None
            else:
                embeding_func = embedding_functions.OpenAIEmbeddingFunction(
                    api_key=open_api_key_os,
                    model_name=model_name
                )
                return embeding_func
    
    def openai_embedding_function(self) -> OpenAIEmbeddings:
        """
        Return object used to create embedding
        """
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            dimensions=512,
            tiktoken_enabled=True,
            tiktoken_model_name="text-embedding-3-small",
            api_key=os.environ.get("OPENAI_API_KEY"),
            organization=None,
            chunk_size=4000, #     Maximum number of texts to embed in each batch
            retry_min_seconds=3,
            max_retries=3,
            disallowed_special="all"
        )

    def get_openai_embeddings(self, documents: List[Document]) -> List[List[float]]:
        """
        Uses OpenAIEmbeddings from langchain_openai to generate embeddings of passed documents.
        """
        embed_obj = OpenAIEmbeddings(
            model="text-embedding-3-small",
            dimensions=512,
            tiktoken_enabled=True,
            tiktoken_model_name="text-embedding-3-small",
            api_key=os.environ.get("OPENAI_API_KEY"),
            organization=None,
            chunk_size=4000, #     Maximum number of texts to embed in each batch
            retry_min_seconds=3,
            max_retries=3,
            disallowed_special="all"
        )

        try:
            print("--------------",type(documents))
            print(type(documents[0]))
            
            embeddings = embed_obj.embed_documents(texts=documents)
            return embeddings
        
        except openai._exceptions.AuthenticationError as AuthenticationError:
            if AuthenticationError.code=='invalid_api_key':
                print("\033[31m"+"Invalid Key - The OpenI api key is invalid."+"\033[0m")
                print(AuthenticationError.message)

        except openai._exceptions.RateLimitError as RateLimitError:
            if RateLimitError.code=='insufficient_quota':
                print("\033[31m"+"Insufficient Quota - Check out your OpenAI package."+"\033[0m")
                print(RateLimitError.message)

        except openai._exceptions.APIConnectionError as APIConnectionError:
            print(APIConnectionError.message)

        except openai._exceptions.APIError as APIError:
            print(APIError.message)

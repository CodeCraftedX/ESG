import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from .embedder import Embedder
from chromadb.api.models.Collection import Collection
import os
from dotenv import load_dotenv
from typing import Union, Dict, Any
from chromadb.api import ClientAPI

# Direct to pysqlite3 for chroma compliance
# Refer to issue https://discuss.streamlit.io/t/issues-with-chroma-and-sqlite/47950
import sqlite3
import sys


# load env vars
load_dotenv()


class ChromaOps:
    """
    Contains methods for operations on Chroma DB.
    Methods are about:
        - Collections
            - Create a collection
            - Get a collection: to perform operations on this collection using this returned collection object
            - Delete a collection
        - RESET the Chroma DB: Deletes all collections and entries.
    
    Once we have the collection object, we can perform actions on it using methods in Chroma DB's collection
    documentation such as:
        - add  : to add embeddings to a collection
        - get  : to get embeddings and their metadata from a collection
        - peek : to get first few records only to check the data
        - query: to get the n_results nearest neighbor embeddings for provided query_embeddings or query_texts
        - modify: to modify the collection name or metadata
        - update: to update the embeddings or documents against the provided/passed ids
        - upsert: to update the embeddings, metadata or documents for provided ids, or create them if they don't exist 
        - delete: to delete the embeddings based on ids and/or a where filter
    """

    def chroma_client(self) -> ClientAPI:
        """
        creates a chroma db client and returns it.
        """
        import sqlite3
        import sys
        

        chroma_client = chromadb.HttpClient(host=os.environ.get('chroma_client_host'), port = os.environ.get('chroma_client_port'))
        return chroma_client


    def create_collection(
            self,
            name: str,
            embedding_function,
            metadata: Dict[str, Any] = None
        ) -> Collection:
        """
        creates a collection in the chroma db. Raises error if the collection already exists.
        
        params:
            name - The name of the collection to create.
            metadata - Optional metadata to associate with the collection.
            embedding_function - Function to use to embed documents. Default is OpenAI's function.
        returns:
            Returns newly created collection of Chroma DB. For performing actions on this collection. 
        """
        chroma_client = self.chroma_client()
        try:
            created_collection = chroma_client.create_collection(
                name=name,
                metadata=metadata,
                embedding_function=embedding_function,
                get_or_create=False, 
            )
            return created_collection
        except Exception:
            raise Exception("The collection could not be created. Either issue in name or another one already exists with this name.")


    def get_or_create_collection(
            self,
            name: str,
            embedding_function=None,
            metadata: Dict[str, Any] = None
        ) -> Collection:
        """
        Creates a Chroma collection if not found. If a collection already exists
        under the passed name, then returns it.
        """
        chroma_client = self.chroma_client()
        try:
            # For HttpClient, embedding_function is optional and can be None
            if embedding_function is not None:
                created_collection = chroma_client.get_or_create_collection(
                    name=name,
                    metadata=metadata,
                    embedding_function=embedding_function,
                )
            else:
                created_collection = chroma_client.get_or_create_collection(
                    name=name,
                    metadata=metadata,
                )
            return created_collection
        except Exception as e:
            print(e)
            raise
        

    def get_collection(
            self,
            collection_name: str,
            embedding_function = None,
            metadata: Dict[str, Any] = None
        ) -> Union[Collection, bool]:
        """
        Returns the collection with the name passed into collection_name or return false if it doesn't exists
        
        params:
            collection_name: name of the collection
            embedding_function: Defaults to OpenAI embedding function from utils of Chroma DB.
        """
        try:
            client = self.chroma_client()
            collection = client.get_collection(
                name=collection_name,
                embedding_function=embedding_function
            )
            return collection
    
        except Exception as e:
            return False
        

    def delete_collection(self, collection_name: str) -> None:
        """
        Deletes a collection with the given name
        """
        client = self.chroma_client()
        client.delete_collection(name=collection_name)


    def reset_chroma(self) -> bool:
        """
        Deletes all the collections and entries in Chroma DB.
        """
        client = self.chroma_client()
        return client.reset()


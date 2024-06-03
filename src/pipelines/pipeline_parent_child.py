# Direct to pysqlite3 for chroma compliance
# Refer to issue https://discuss.streamlit.io/t/issues-with-chroma-and-sqlite/47950
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

sys.path.append("..") # For getting access to the components folder
from components.loader import DataLoader
from components.database_ops import DBOps
from components.file_reader import get_files
from components.chroma_ops import ChromaOps
from components.metadata import Metadata
from components.embedder import Embedder
from components.retrieve import Retriever
from components.memory import ChatMemory
from components.chain import Chainer
from components.semantic_guardrails import route_layer

from langfuse.callback import CallbackHandler
from langchain_openai import ChatOpenAI
from langchain.schema import BaseRetriever
from langchain.storage import InMemoryStore
from langchain.docstore.document import Document
from langchain.memory.chat_memory import BaseChatMemory
from langchain.chains.base import Chain

import httpx
import os
import json

from dotenv import load_dotenv
from typing import List, Tuple, Union, Dict, Any
from chromadb.api.models.Collection import Collection
# load env vars
load_dotenv()

class ParentChildPipeline:
    """
    Complete end to end pipeline utilizing Parent Child Retriever
    """
    def __init__(self, docs_folder_path: str) -> None:
        try:
            self.db_ops = DBOps()
            self.conn = self.db_ops.connection()
            self.docs_folder_path = docs_folder_path
            if not os.path.isdir(self.docs_folder_path):
                raise NotADirectoryError(f"{self.docs_folder_path} is not a directory")
            
        except Exception as e:
            raise e
        
    def __pipeline_load_docs_into_postgres(self, files: List[str]) -> List[str]:
        """
        Loads files from a specific file directory into PostgreSQL database 
        """
        try:
            for file in files:
                self.db_ops.save_file_to_postgres(conn=self.conn, file_path=file, table_name="information", col_name="name")
        except Exception as e:
            raise e
        
    def __pipeline_load_docs_from_postgres(self) -> List[str]:
        '''
        Loading only those without LOADED status
        '''
        try:
            all_files_in_database = self.db_ops.get_all_file_paths(conn=self.conn, table_name="information", file_path_col="name", loaded_flag=True, file_status_col="status")
            all_files_in_database = [file_path for tpl in all_files_in_database for file_path in tpl]
            print(len(all_files_in_database), all_files_in_database)
            return all_files_in_database
        except Exception as e:
            raise e
        
    def __pipeline_update_file_status_postgres(self, files_on_server: List[str]) -> None:
        """
        Update files status to LOADED in the postgres database
        """
        try:
            conn = self.db_ops.connection()
            self.db_ops.update_file_status(conn=conn, file_paths=files_on_server, table_name="information", file_path_col="name", file_status_col="status")
        except Exception as e:
            raise e
    
    def __pipeline_load_documents(self, all_files_in_database: List[str], metadata: Dict[str, Metadata]) -> List[Document]:
        """
        Load Documents given the list of path to the files
        """
        try:
            # Opening and reading the files
            all_loaded_files = []
            lc_pdf_loader = DataLoader()
            for _file in all_files_in_database:
                media_path = os.path.join(self.docs_folder_path, _file)
                loaded = lc_pdf_loader.load_documents(media_path)
                for load in loaded:
                    load.metadata = load.metadata | metadata[media_path]
                all_loaded_files.append(loaded)

            print("Num of loaded files: ",len(all_loaded_files))
            return all_loaded_files
        except Exception as e:
            raise e
    
    def __pipeline_chroma_initialize_collection(self, collection_name: str) -> Tuple[ChromaOps, Collection, str]:
        """
        Creates or Get the collection
        """
        try:
            vec_ops = ChromaOps()
            openai_key = os.environ.get('OPENAI_API_KEY')
            embedder = Embedder()
            embed_func = embedder.chroma_openai_embedding_function(open_api_key=openai_key)
            iso_collection = vec_ops.get_or_create_collection(
                name=collection_name,
                embedding_function=embed_func,
                metadata={"hnsw:space" : "cosine"}) # l2, cosine, ip:inner-product
            print(f"The name of collection is: {iso_collection.name}\n\n")
            return (vec_ops, iso_collection)
        except Exception as e:
            raise e
    
    def __pipeline_initialize_parent_child_retriever(self, vec_ops: ChromaOps, collection_name: str) -> BaseRetriever:
        """
        Initialize the Parent Child Retriever
        """
        try:
            chroma_client = vec_ops.chroma_client()
            store = InMemoryStore()
            retriever_instance = Retriever.parent_child_retriever(Retriever, chroma_client=chroma_client, collection_name=collection_name, store=store)
            return retriever_instance
        except Exception as e:
            raise e
    
    def __pipeline_create_embedding_in_collection(self, docs: List[Document], retriever_instance: BaseRetriever) -> None:
        """
        Creates Embedding using OpenAI
        """
        try:
            print(docs[:2])
            retriever_instance.add_documents(docs)
        except Exception as e:
            raise e
    
    def __pipeline_check_embeddings(self, iso_collection: Collection) -> None:
        """
        Checks if the embeddings are retrieved
        """
        try:
            retrieved_embeds = iso_collection.peek(limit=100000)
            return len(retrieved_embeds["embeddings"])
        except Exception as e:
            return 0

    def __pipeline_setup_LLM(self, retriever_instance: BaseRetriever) -> Tuple[BaseChatMemory, Chain]:
        """
        Setup LLM and QA Chain
        """
        try:
            # Setup LLM and QA chain; set temperature low to keep hallucinations in check
            LLM = ChatOpenAI(model_name="gpt-3.5-turbo-0125", temperature=0, streaming=False)

            # Retriever : BaseRetrieval with compression
            retriever_obj = retriever_instance 

            # Memory : ConversationBufferMemory
            mem_instance = ChatMemory()
            MEMORY = mem_instance.init_conv_buf_memory()

            # Conversational Chains
            chn_instance = Chainer()
            conv_chain = chn_instance.retrieval_chain(retriever_obj, MEMORY, LLM)
            # flare_chain = chn_instance.retrieval_chain(retriever_obj, MEMORY, LLM, use_flare=True)
            # moderated_conv_chain = chn_instance.moderated_chain(retriever=retriever_obj, MEMORY=MEMORY, LLM=LLM, use_flare=False)
            
            return MEMORY, conv_chain
            
        except Exception as e:
            raise e
    
    def __get_topic_from_query(self, query: str) -> Union[None, str]:
        return route_layer(query).name
    
    def __pipeline_qa_cycle(self, MEMORY: BaseChatMemory, conv_chain: Chain, langfuse_handler: Union[None, CallbackHandler] = None) -> None: 
        """
        Question answering with the bot
        """
        
        try:
            # QA Cycle
            user_query = "What is ESG?"
            conversation_type = self.__get_topic_from_query(user_query)
            if conversation_type is not None:
                print(f"Could't answer about {conversation_type}")
                
            params = {
                "question": user_query,
                "chat_history": MEMORY.chat_memory.messages,
            }

            # lang_response = moderated_conv_chain.run(params)
            if langfuse_handler is None:
                lang_response = conv_chain.invoke(params)
            else:
                lang_response = conv_chain.invoke(params, config={"callbacks": [langfuse_handler]})
            
            print("LLM Response: ", lang_response["answer"])
            print(self.__generate_unique_references(lang_response['source_documents']))

        except httpx.UnsupportedProtocol as mapped_exc:
            # Handle the specific exception
            print("Couldn't send trace back to LangFuse. Caught UnsupportedProtocol exception:")
            pass
        
        except Exception as e:
            raise e
    
    def __generate_unique_references(self, docs):
        unique_references = set()
        for doc in docs:
            metadata = doc.metadata
            ref = (f"Author: {metadata.get('author', 'N/A')}\n"
                f"Authorizing Body: {metadata.get('authorizing_body', 'N/A')}\n"
                f"File Path: {metadata.get('file_path', 'N/A')}\n"
                f"Page: {metadata.get('page', 'N/A')}\n"
                f"Publication Date: {metadata.get('publication_date', 'N/A')}\n"
                f"Related Standards: {metadata.get('related_standards', 'N/A')}\n"
                f"Revision History: {metadata.get('revision_history', 'N/A')}\n"
                f"Source: {metadata.get('source', 'N/A')}\n"
                f"Standard Abstract: {metadata.get('standard_abstract', 'N/A')}\n"
                f"Standard Edition: {metadata.get('standard_edition', 'N/A')}\n"
                f"Standard Reference Number: {metadata.get('standard_reference_number', 'N/A')}\n"
                f"Standard Title: {metadata.get('standard_title', 'N/A')}\n"
                f"Title: {metadata.get('title', 'N/A')}\n"
                f"Total Pages: {metadata.get('total_pages', 'N/A')}\n")
            unique_references.add(ref)
        
        return '\n'.join(unique_references)
    
    def __get_metadata_for_files(self, files: List[str], **kwargs: Any) -> Dict[str, Metadata]:
        """
        Return metadata for each file either taken from user input or provided through code (hardcoded) or passed json file for metadata for each file
        
        Usage:
        
            .. code-block:: python

                hardcoded_metadata = {
                    "file1.pdf": { # relative path
                        "standard_title": "Example Standard",
                        "publication_date": "2024-05-24",
                        "standard_abstract": "This is an example abstract.",
                        "standard_edition": "First Edition",
                        "standard_reference_number": "REF123",
                        "related_standards": ["ISO:14001", "ISO:9001"],
                        "authorizing_body": "ISO",
                        "revision_history": ["ISO:14001"]
                        }
                }
                metadata_file = "metadata.json"
                # Example metadata.json
                '''
                {
                    "file2.pdf": { # relative path
                        "standard_title": "Example Standard",
                        "publication_date": "2024-05-24",
                        "standard_abstract": "This is an example abstract.",
                        "standard_edition": "First Edition",
                        "standard_reference_number": "REF123",
                        "related_standards": ["ISO:14001", "ISO:9001"],
                        "authorizing_body": "ISO",
                        "revision_history": ["ISO:14001"]
                    }
                }
                '''
                files = ["file1.pdf", "file2.pdf", "file3.pdf"]
                metadata = self.__get_metadata_for_files(files, hardcoded_metadata=hardcoded_metadata, metadata_file=metadata_file)

        """
        metadata = {}

        # Extract hardcoded metadata and metadata file from kwargs
        hardcoded_metadata = kwargs.get('hardcoded_metadata', {})
        metadata_file = kwargs.get('metadata_file', None)

        # Load metadata from JSON file if provided
        if metadata_file:
            with open(metadata_file, 'r') as f:
                file_metadata = json.load(f)
                # Ensure that the metadata is correctly keyed by filenames
                for file, data in file_metadata.items():
                    metadata[file] = data

        # Merge hardcoded metadata
        for file, data in hardcoded_metadata.items():
            if file in metadata:
                metadata[file].update(data)
            else:
                metadata[file] = data

        # Get metadata from user input if not already provided
        for file in files:
            if file not in metadata:
                standard_number = input(f"Enter standard_number for {file}: ")
                standard_title = input(f"Enter standard_title for {file}: ")
                standard_abstract = input(f"Enter standard_abstract for {file}: ")
                publication_date = input(f"Enter publication_date for {file}: ")
                standard_edition = input(f"Enter standard_edition for {file}: ")
                standard_reference_no = input(f"Enter standard_reference_no for {file}: ")
                related_standards = input(f"Enter related_standards for {file} separated by space: ")
                related_standards = list(map(str, related_standards.split()))
                authorizing_body = input(f"Enter authorizing_body for {file}: ")
                revision_history = input(f"Enter revision_history for {file} separated by space: ")
                revision_history = list(map(str, revision_history.split()))
                
                metadata[file] = {
                    "standard_number": standard_number, "standard_title": standard_title, 
                    "standard_abstract": standard_abstract, "publication_date": publication_date,
                    "standard_edition": standard_edition, "standard_reference_no": standard_reference_no,
                    "related_standards": related_standards, "authorizing_body": authorizing_body,
                    "revision_history": revision_history
                }
                
        return metadata
    
    def main_pipeline(self, langfuse_handler: Union[None, CallbackHandler] = None):
        """
        Main Pipeline
        """
        files = get_files(file_dir=self.docs_folder_path) # ['../../media/ISO-22000_food.pdf', ...]
        
        metadata_file = os.path.dirname(__file__) + "/metadata.json"
        
        metadata = self.__get_metadata_for_files(files, metadata_file=metadata_file)
        print(metadata)
        
        self.__pipeline_load_docs_into_postgres(files)
        all_files_in_database = self.__pipeline_load_docs_from_postgres()
        files_on_server = [file for file in all_files_in_database]
        self.__pipeline_update_file_status_postgres(files_on_server)
        
        all_loaded_files = self.__pipeline_load_documents(all_files_in_database, metadata)

        collection_name = 'iso-standards-parent-child'
        vec_ops, iso_collection = self.__pipeline_chroma_initialize_collection(collection_name)

        retriever_instance = self.__pipeline_initialize_parent_child_retriever(vec_ops, collection_name)
        
        len_embeddings = self.__pipeline_check_embeddings(iso_collection)
        if len_embeddings == 0:
            docs = [doc for docs in all_loaded_files for doc in docs]
            self.__pipeline_create_embedding_in_collection(docs, retriever_instance)
        
        MEMORY, conv_chain = self.__pipeline_setup_LLM(retriever_instance)
        self.__pipeline_qa_cycle(MEMORY, conv_chain, langfuse_handler)

if __debug__:
    parent = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    media_path = os.path.join(parent, 'media')
    mp = ParentChildPipeline(docs_folder_path=media_path)
    mp.main_pipeline()
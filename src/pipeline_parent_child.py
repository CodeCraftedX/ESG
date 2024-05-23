# Direct to pysqlite3 for chroma compliance
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

from components.loader import DataLoader
from components.database_ops import DBOps
from components.file_reader import get_files
from components.transformer import Transformer
from components.chroma_ops import ChromaOps
from components.embedd import Embedder
from langchain_openai import ChatOpenAI
from components.retrieve import Retriever, ParentDocumentRetriever, SelfQueryRetriever
from langchain.storage import InMemoryStore
from components.memory import ChatMemory
from langchain.docstore.document import Document
from components.chain import Chainer
from langchain.memory import ConversationBufferMemory, ConversationBufferWindowMemory, ConversationSummaryMemory, ConversationSummaryBufferMemory
from chromadb.api.models.Collection import Collection
from chromadb.api.client import Client
from langchain.chains.base import Chain
from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain
import os
import uuid
import openai
from dotenv import load_dotenv
from typing import List, Tuple, Optional, Union
# load env vars
load_dotenv()


class ParentChildPipeline:
    """
    Contains pipelines for:
    - database population
    - retrieval chains for chat
    """
    def __init__(self, docs_folder_path: str = 'media') -> None:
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
    
    def __pipeline_load_documents(self, all_files_in_database: List[str]) -> List[Document]:
        """
        Load Documents given the list of path to the files
        """
        try:
            # Opening and reading the files
            all_loaded_files = []
            lc_pdf_loader = DataLoader()
            for _file in all_files_in_database:
                parent = os.path.dirname(os.path.dirname(__file__))
                media_path = os.path.join(parent, 'media', _file)
                loaded = lc_pdf_loader.load_documents(media_path)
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
            embd_func = embedder.chroma_openai_embedding_function(open_api_key=openai_key)
            iso_collection = vec_ops.get_or_create_collection(
                name=collection_name,
                embedding_function=embd_func,
                metadata={"hnsw:space" : "cosine"}) # l2, cosine, ip:inner-product
            print(f"The name of collection is: {iso_collection.name}\n\n")
            return (vec_ops, iso_collection)
        except Exception as e:
            raise e
    
    def __pipeline_initialize_parent_child_retriever(self, vec_ops: ChromaOps, collection_name: str) -> Union[Retriever, ParentDocumentRetriever, SelfQueryRetriever]:
        """
        Initialize the Parent Child Retriever
        """
        try:
            chroma_clnt = vec_ops.chroma_client()
            store = InMemoryStore()
            rtrv_instance = Retriever.parent_child_retriever(Retriever, chroma_client=chroma_clnt, collection_name=collection_name, store=store)
            return rtrv_instance
        except Exception as e:
            raise e
        
    
    def __pipeline_create_embedding_in_collection(self, docs: List[Document], rtrv_instance: Union[Retriever, ParentDocumentRetriever, SelfQueryRetriever]) -> None:
        """
        Creates Embedding using OpenAI
        """
        try:
            rtrv_instance.add_documents(docs)
        except Exception as e:
            raise e
    
    def __pipeline_check_embeddings(self, iso_collection: Collection) -> None:
        """
        Checks if the embeddings are retrieved
        """
        try:
            retrieved_embeds = iso_collection.peek(limit=100000)
            print(len(retrieved_embeds['embeddings']), len(retrieved_embeds['embeddings'][0]))
            return len(retrieved_embeds["embeddings"])
        except Exception as e:
            raise e

    def __pipeline_setup_LLM(self, rtrv_instance: Union[Retriever, ParentDocumentRetriever, SelfQueryRetriever]) -> Tuple[Union[ConversationBufferMemory, ConversationBufferWindowMemory, ConversationSummaryMemory, ConversationSummaryBufferMemory], ConversationalRetrievalChain]:
        """
        Setup LLM and QA Chain
        """
        try:
            # Setup LLM and QA chain; set temperature low to keep hallucinations in check
            LLM = ChatOpenAI(model_name="gpt-3.5-turbo-0125", temperature=0, streaming=False)

            # Retriever : BaseRetrieval with compression
            retriever_obj = rtrv_instance 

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
    
    def __pipeline_qa_cycle(self, MEMORY: Union[ConversationBufferMemory, ConversationBufferWindowMemory, ConversationSummaryMemory, ConversationSummaryBufferMemory], conv_chain: Chain) -> None: 
        """
        Question answering with the bot
        """
        
        try:
            # QA Cycle
            flare_choice = input("If FLARE, enter F").lower()

            while True:
                user_query = input("Enter your question or Q for quit: \n")

                if user_query.lower()=='q':
                    print("Thanks for the chat. Now quitting.")
                    break

                if flare_choice=='f':
                    params = {'user_input' : user_query}
                else:
                    params = {
                        "question": user_query,
                        "chat_history": MEMORY.chat_memory.messages,
                    }

                # lang_response = moderated_conv_chain.run(params)
                lang_response = conv_chain.invoke(params)
                print(lang_response)
            
        except Exception as e:
            raise e
    
    def main_pipeline(self):
        """
        Main Pipeline
        """
        files = get_files(file_dir=self.docs_folder_path)
        self.__pipeline_load_docs_into_postgres(files)
        all_files_in_database = self.__pipeline_load_docs_from_postgres()
        files_on_server = ['media/'+file for file in all_files_in_database]
        self.__pipeline_update_file_status_postgres(files_on_server)
        
        all_loaded_files = self.__pipeline_load_documents(all_files_in_database)

        collection_name = 'iso-standards'
        vec_ops, iso_collection = self.__pipeline_chroma_initialize_collection(collection_name)

        rtrv_instance = self.__pipeline_initialize_parent_child_retriever(vec_ops, collection_name)
        
        len_embds = self.__pipeline_check_embeddings(iso_collection)
        if len_embds == 0:
            docs = [doc for docs in all_loaded_files for doc in docs]
            self.__pipeline_create_embedding_in_collection(docs, rtrv_instance)
        
        MEMORY, conv_chain = self.__pipeline_setup_LLM(rtrv_instance)
        self.__pipeline_qa_cycle(MEMORY, conv_chain)

if __name__ == "__main__":
    mp = ParentChildPipeline()
    mp.main_pipeline()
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
from langchain.chains.query_constructor.schema import AttributeInfo
from langchain_openai import ChatOpenAI
from components.retrieve import Retriever, ParentDocumentRetriever, SelfQueryRetriever
from components.memory import ChatMemory
from langchain.docstore.document import Document
from components.chain import Chainer
from langchain.memory import ConversationBufferMemory, ConversationBufferWindowMemory, ConversationSummaryMemory, ConversationSummaryBufferMemory
from chromadb.api.models.Collection import Collection
from chromadb.api.client import Client
from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain
import os
import uuid
import openai
from dotenv import load_dotenv
from langchain.chains.base import Chain
from typing import List, Tuple, Optional, Union, Dict, Any
# load env vars
load_dotenv()

metadata_field_info = [
    AttributeInfo(
        name="source",
        description="Source path of the PDF file",
        type="string",
    ),
    AttributeInfo(
        name="file_path",
        description="File path of the PDF file",
        type="string",
    ),
    AttributeInfo(
        name="page",
        description="Current page number in the PDF",
        type="integer",
    ),
    AttributeInfo(
        name="total_pages",
        description="Total number of pages in the PDF",
        type="integer",
    ),
    AttributeInfo(
        name="format",
        description="PDF format version",
        type="string",
    ),
    AttributeInfo(
        name="title",
        description="Title of the PDF document",
        type="string",
    ),
    AttributeInfo(
        name="author",
        description="Author of the PDF document",
        type="string",
    ),
    AttributeInfo(
        name="subject",
        description="Subject of the PDF document",
        type="string",
    ),
    AttributeInfo(
        name="keywords",
        description="Keywords associated with the PDF document",
        type="string",
    ),
    AttributeInfo(
        name="creator",
        description="Creator software of the PDF document",
        type="string",
    ),
    AttributeInfo(
        name="producer",
        description="Producer software of the PDF document",
        type="string",
    ),
    AttributeInfo(
        name="creationDate",
        description="Date when the PDF file was created",
        type="string",
    ),
    AttributeInfo(
        name="modDate",
        description="Date when the file is modified",
        type="string",
    ),
    AttributeInfo(
        name="trapped",
        description="Trapping status of the PDF document",
        type="string",
    ),
]

document_content_description = '''
This document contains information about the "Standards and Guidelines for Quality Assurance in the European Higher Education Area (ESG) 2015." It outlines a framework developed by key European stakeholders to ensure the quality of higher education across Europe. The ESG support the Bologna Process, aiming to harmonize educational standards and promote mutual recognition of qualifications within the European Higher Education Area (EHEA).
The ESG are divided into three parts: Internal Quality Assurance, External Quality Assurance, and Quality Assurance Agencies. Internal Quality Assurance focuses on institutional policies and processes, External Quality Assurance covers standards for external evaluations, and the third part sets standards for the quality assurance agencies themselves.
The document emphasizes the need for a student-centered learning approach, continuous program monitoring, and collaboration among stakeholders. It is designed to be flexible, allowing adaptation to various national and institutional contexts, while promoting mutual trust, recognition, and mobility of students and staff across Europe. The ESG 2015 are pivotal in fostering a culture of quality and accountability in higher education, contributing to a more integrated and competitive European Higher Education Area.'''

class SelfQueryPipeline:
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
        
    def __remove_empty_fields(self, d: Dict[str, Any]) -> Dict[str, Any]:
        """
        Remove fields with empty string values from a dictionary.

        Args:
        d (dict): The input dictionary.

        Returns:
        dict: A new dictionary with empty string values removed.
        """
        return {k: v for k, v in d.items() if v != ""}

    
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
                
                # # Removing empty metadata fields
                # for doc in loaded:
                #     if len(doc.page_content) == 0:
                #         continue
                #     doc.metadata = self.__remove_empty_fields(doc.metadata)
                #     all_loaded_files.append(doc)

                all_loaded_files.append(loaded)
                
            print("Num of loaded files: ", len(all_loaded_files))
            # print("Document: ", all_loaded_files[0])
            return all_loaded_files
        except Exception as e:
            raise e
    
    def __pipeline_files_chunking_splitting(self, all_loaded_files: List[Document]) -> Tuple[List[List[str]], List[List[dict]]]:
        """
        Do the chunking and splitting of the files
        """
        try:
            chunker = Transformer()
            chunked_files = []
            chunked_metadata = []
            for file in all_loaded_files:
                file_chunked_contents = []
                file_chunked_metadata = []
                for page in file:  # Extract each page's contents from the loaded file of langchain type: Document
                    content = page.page_content
                    metadata = page.metadata
                    chunked_content = chunker.recursive_char_text_chunker_tiktoken(text=content, chunk_size=100, chunk_overlap=0)
                    file_chunked_contents.extend(chunked_content)
                    # Replicate metadata for each chunk
                    file_chunked_metadata.extend([metadata] * len(chunked_content))
                chunked_files.append(file_chunked_contents)
                chunked_metadata.append(file_chunked_metadata)
            return (chunked_files, chunked_metadata)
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
                metadata={"hnsw:space" : "cosine"}
                ) # l2, cosine, ip:inner-product
            print(f"The name of collection is: {iso_collection.name}\n\n")
            return (vec_ops, iso_collection)
        except Exception as e:
            raise e
    
    def __pipeline_initialize_self_query_retriever(self, vec_ops: ChromaOps, collection_name: str, document_content_description: str, metadata_field_info: List[AttributeInfo]) -> Union[Retriever, ParentDocumentRetriever, SelfQueryRetriever]:
        """
        Initialize the Self Query Retriever
        """
        try:
            chroma_clnt = vec_ops.chroma_client()
            rtrv_instance = Retriever.self_query_retriever(Retriever, chroma_client=chroma_clnt, collection_name=collection_name, document_content_description=document_content_description, metadata_field_info=metadata_field_info)
            return rtrv_instance
        except Exception as e:
            raise e
        
    
    def __pipeline_create_embedding_in_collection(self, chunked_files: List[List[str]], chunked_metadata: List[List[dict]], iso_collection: Collection) -> None:
        """
        Creates Embedding using OpenAI
        """
        for doc_texts, doc_metadata in zip(chunked_files, chunked_metadata):
            try:
                iso_collection.add(
                    ids=[str(uuid.uuid4()) for _ in range(len(doc_texts))],
                    documents=doc_texts,
                    metadatas=doc_metadata
                )
            except openai._exceptions.RateLimitError as RateLimitError:
                if RateLimitError.code == "insufficient_quota":
                    print("\033[31m" + "Cannot generate embeddings: insufficient_quota" + "\033[0m")
            except openai._exceptions.AuthenticationError as AuthenticationError:
                if AuthenticationError.code=='invalid_api_key':
                    print("\033[31m"+"Invalid Key - The OpenI api key is invalid."+"\033[0m")
                    print(AuthenticationError.message)
            except openai._exceptions.APIConnectionError as APIConnectionError:
                print(APIConnectionError.message)
            except openai._exceptions.APIError as APIError:
                print(APIError.message)
            except openai.error.InvalidRequestError as e:
                print(f"Invalid request error: {e}")
            except openai.error.OpenAIError as e:
                print(f"OpenAI API error: {e}")
        
    def __pipeline_check_embeddings(self, iso_collection: Collection) -> None:
        """
        Checks if the embeddings are retrieved
        """
        try:
            retrieved_embeds = iso_collection.peek(limit=100000)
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
                print("LLM Response: ", lang_response)
            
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
        print(type(all_loaded_files), type(all_loaded_files[0]))
        chunked_files, chunked_metadata = self.__pipeline_files_chunking_splitting(all_loaded_files)

        collection_name = 'iso-standards'
        vec_ops, iso_collection = self.__pipeline_chroma_initialize_collection(collection_name)

        rtrv_instance = self.__pipeline_initialize_self_query_retriever(vec_ops, collection_name, document_content_description, metadata_field_info)
        
        len_embds = self.__pipeline_check_embeddings(iso_collection)
        if len_embds == 0:
            self.__pipeline_create_embedding_in_collection(chunked_files, chunked_metadata, iso_collection)
        
        MEMORY, conv_chain = self.__pipeline_setup_LLM(rtrv_instance)
        self.__pipeline_qa_cycle(MEMORY, conv_chain)

if __name__ == "__main__":
    mp = SelfQueryPipeline()
    mp.main_pipeline()
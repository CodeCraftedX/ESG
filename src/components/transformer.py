# Direct to pysqlite3 for chroma compliance
# Refer to issue https://discuss.streamlit.io/t/issues-with-chroma-and-sqlite/47950
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

from typing import Union, List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents.base import Document


class Transformer:
    """
    Transforms the loaded file.
    Transforming of documents include different manipulations of the doc such as splitting, chunking,
    combining, filtering, translating etc.
    
    This class contains methods pertaining to:
    - Splitting and Chunking
    using different splitters and chunkers.

    params:
        document : list of objects of type : langchain_core.documents.base.Document
                   These objects are returned from  Docx2txtLoader, PyMuPDFLoader, CSVLoader, and TextLoader
                   loaders. Actually these are dictionaries that contain loaded text from the doc and its metadata.
    """
    
    def recursive_char_text_chunker(
            self,
            text : str,
            chunk_size: int=100,
            chunk_overlap: int=0
        ) -> List[str]:
        """
        Splits string into chunks and returns a list of chunks.
        Uses character based chuncking.# Direct to pysqlite3 for chroma compliance
# Refer to issue https://discuss.streamlit.io/t/issues-with-chroma-and-sqlite/47950

        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function = len,
        )
        return text_splitter.split_text(text)


    def recursive_char_text_chunker_tiktoken(
            self,
            text: str,
            chunk_size: int=100,
            chunk_overlap: int=0
        ) -> List[str]:
        """
        Splits document into chunks and returns a list of chunks.
        Uses RecursiveCharacterTextSplitter for tiktoken from LangChain.
        Uses token counts instead of chracters for chunking.
        Creates tokens complaint with OpenAI  cl100k_base embedding models class.
        """
        text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name='cl100k_base',
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            disallowed_special="all",
        )

        return text_splitter.split_text(text=text)


from typing import Union, List
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain.document_loaders.word_document import Docx2txtLoader
from langchain.document_loaders.pdf import PyMuPDFLoader
from langchain.document_loaders.csv_loader import CSVLoader
from langchain.document_loaders.text import TextLoader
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
    
    def recursive_char_text_chunker_tiktoken(
        document: List[Document],
        chunk_size: int=100,
        chunk_overlap: int=0
    ) -> List:
            """
            Splits document into chunks and returns a list of chunks.
            Uses RecursiveCharacterTextSplitter from LangChain 
            """
            text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                encoding_name='gpt-3',
                model_name= 'gpt-3-instruct',
                disallowed_special="all",
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )

            return text_splitter.split_documents(document)

    
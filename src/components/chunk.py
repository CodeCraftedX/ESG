from typing import Union, List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyMuPDFLoader,
    TextLoader,
)


class Chunker:
    """
    Contains different chunking schemes for text chunking.
    Chunkers:
        - RecursiveCharacterTextSplitter : LangChain's built-in
        - tiktoken
        - 
    """
    
    def recursive_char_text_chunker(
        document: Union[CSVLoader, Docx2txtLoader, PyMuPDFLoader, TextLoader],
        chunk_size: int=2000,
        chunk_overlap: int=0
    ) -> List:
        """
        Splits document into chunks and returns a list of chunks.
        Uses RecursiveCharacterTextSplitter from LangChain 
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        return splitter.split_documents(document)
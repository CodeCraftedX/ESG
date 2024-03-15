from typing import Iterator, Union, List
from langchain.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyMuPDFLoader,
    TextLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter


class DataLoader:
    """
    Contains methods to load data using LangChain loaders for different file types and loading schemes.
    """

    def load_documents(file: str, filetype: str = '.pdf') -> Union[CSVLoader, Docx2txtLoader, PyMuPDFLoader, TextLoader]:
        """
        Loads files such as PDF, Docx, CSV.
        Returns loaded file
        """
        try:
            if filetype == '.pdf':
                loader = PyMuPDFLoader(file)
            elif filetype == '.docx':
                loader = Docx2txtLoader(file)
            elif filetype == '.csv':
                loader = CSVLoader(file, encoding='utf-8')
            elif filetype == '.txt':
                loader = TextLoader(file, encoding='utf-8')

            return loader.load()

        except Exception as e:
            print(f'\033[31m{e}')
            return []

    def split_documents(
        document: Union[CSVLoader, Docx2txtLoader, PyMuPDFLoader, TextLoader],
        chunk_size: int=2000,
        chunk_overlap: int=0
    ) -> List:
        """
        Splits document into chunks and returns a list of chunks.

        params:
            document : 
            chunk_size : 
            chunk_overlap : 
        returns:

        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        return splitter.split_documents(document)


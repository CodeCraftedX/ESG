from typing import Union, List
from langchain_community.document_loaders.pdf import PyMuPDFLoader
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_community.document_loaders.text import TextLoader
from langchain_community.document_loaders.word_document import Docx2txtLoader


class DataLoader:
    """
    Contains methods to load data using LangChain loaders for different file types and loading schemes.
    """

    def load_documents(self, file: str, filetype: str = '.pdf', meta_load=True)  -> Union[List[PyMuPDFLoader], List[CSVLoader], List[TextLoader], List[Docx2txtLoader]]:
        """
        Loads files such as PDF, Docx, CSV.
        PyMuPDFLoader : Returns loaded file as a List of dictionary objects of the document. Each dict obj is one page.
        The dictionary object is of type: langchain_core.documents.base.Document

        params:
            meta_load : If meta_load is set to False, then metadata is not loaded 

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

            # return loader.alazy_load() # async lazy load for performance gain
            return loader.load()

        except Exception as e:
            print(f"\033[31m {e} \033[0m")
            return []

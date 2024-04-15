# Direct to pysqlite3 for chroma compliance
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')



from dotenv import load_dotenv
# load env vars
load_dotenv()


class pipelines:
    """
    Contains pipelines for:
    - database population
    - retrieval chains for chat
    """
    def pipline_load_docs_into_postgres():
        """
        Loads files from a specific file directory into PostgreSQL database 
        """
        pass
    

    def pipeline_chroma_populate_through_chroma_wrapper():
        """
        populates Chroma database by:
        - Loading files from the postgres into memory,
        - Chunking them according to the passed parameters and using the selected chunker,
        - Create embeddings of the documents using Chroma DB's wrapper for embedding generation
        - Saves the embeddings alongwith the documents and their metadata to chroma db
        """
        pass
        

    def pipeline_chroma_populate_manually():
        """
        populates Chroma database by:
        - Loading files from the postgres into memory,
        - Chunking them according to the passed parameters and using the selected chunker,
        - Create embeddings of the documents using OpenAI's Embedding API
        - Saves the embeddings alongwith the documents and their metadata to chroma db
        """
        pass

    

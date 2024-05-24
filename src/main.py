# Direct to pysqlite3 for chroma compliance
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

from components.loader import DataLoader
from components.database_ops import DBOps
from components.file_reader import get_files
from components.transformer import Transformer
from components.chroma_ops import ChromaOps
from components.embedder import Embedder
import os
from dotenv import load_dotenv
import openai
import uuid
from langchain_openai import OpenAIEmbeddings

# load env vars
load_dotenv()

"""
1- Load files from file system to Database and Server
2- Load files from Database for processing: without loaded status
3- Update files' status to LOADED 
4- Open these files and Read
5- Chunking of these files
6- Embedding generation of these files
7- 
x- Perform QA / Chat on these files
"""


db_ops = DBOps()
conn = db_ops.connection()

""" 1 """
# get file paths
files = get_files(file_dir="data_to_load_from_2_db")
# load it in DB
for file in files:
    db_ops.save_file_to_postgres(conn=conn, file_path=file, table_name="information", col_name="name")


""" 2 """
# loading only those without LOADED status
conn = db_ops.connection()
# files_without_loaded_status = db_ops.get_all_file_paths(conn=conn, table_name="information", file_path_col="name", loaded_flag=False, file_status_col="status")

# loading all files irrespective of the LOADED status
conn = db_ops.connection()
all_files_in_database = db_ops.get_all_file_paths(conn=conn, table_name="information", file_path_col="name", loaded_flag=True, file_status_col="status")
all_files_in_database = [file_path for tpl in all_files_in_database for file_path in tpl]
print(len(all_files_in_database))


""" 3 """
# update_file_status - Actually, the status will be updated when loaded in vector DB.
files_on_server = ["media/ISO-22000_food.pdf", "media/ESG_2015_education.pdf", "media/ISO-13485_medical_devices.pdf", "media/iso-37001_anti_bribery.pdf"]
conn = db_ops.connection()
db_ops.update_file_status(conn=conn, file_paths=files_on_server, table_name="information", file_path_col="name", file_status_col="status")

""" 4 """
# Opening and reading the files
all_loaded_files = []
lc_pdf_loader = DataLoader()
for _file in all_files_in_database:
    loaded = lc_pdf_loader.load_documents(_file)
    all_loaded_files.append(loaded)

print("Num of loaded files: ",len(all_loaded_files))

""" 5 """
# Chunking and splitting the files
chunker = Transformer()

chunked_files = []
for file in all_loaded_files:
    file_chunked_contents = []
    for page in file: # extract each page contents from the loaded file of langchain type: Documents; chunk it
        content = page.page_content
        chunked_content = chunker.recursive_char_text_chunker_tiktoken(text=content, chunk_size = 100, chunk_overlap= 0)
        file_chunked_contents.append(chunked_content)
    # file_chunked_contents is list of list. Flattening it.
    file_chunked_contents = [chunk for page in file_chunked_contents for chunk in page]
    chunked_files.append(file_chunked_contents)
    break

print(f"Total chunked files are: {len(chunked_files)}\n")
# print(chunked_files[0])
# print(len(chunked_files[0]))



""" 6 """
# Chroma Operations

# Create, get a Collection, delete a collection
# Embeddings: add, get, peek, delete
# Reset Vec. DB

# create a collection: iso standards
vec_ops = ChromaOps()

openai_key = os.environ.get('OPENAI_API_KEY')
print(openai_key)
embedder = Embedder()
collection_name = "iso-standards"
embed_func = embedder.chroma_openai_embedding_function(open_api_key=openai_key)
iso_collection = vec_ops.get_or_create_collection(
    name=collection_name,
    embedding_function=embed_func,
    metadata={"hnsw:space" : "cosine"}) # l2, cosine, ip:inner-product

print(f"The name of collection is: {iso_collection.name}\n\n")

# #---------------
# for file in chunked_files: # chunked files is a list of lists; each list is a complete file; each files is a list of chunks
#     print(len(file))
#     print(file)
#     for chunk in file:
#         print(chunk)
#         break
# #---------------
# EMBEDDINGS
# ----------------

# # Embedding generation via OpenAI_Embedding Function
# print("---**", len(chunked_files[0]))
# embeddings_list = embedder.get_openai_embeddings(documents=chunked_files[0])
# print(type(embeddings_list))

# print(f"Embeddings are: \n\n {embeddings_list[0]} \n\n")


# *** Embeddings via Chroma DB generation and Saving ***
# file_1 = chunked_files[0]
# try:
#     iso_collection.add(ids=[str(uuid.uuid4()) for _ in range(len(file_1))], documents=file_1)
# except openai._exceptions.RateLimitError as RateLimitError:
#     if RateLimitError.code=="insufficient_quota":
#         print("\033[31m"+"Cannot generate embeddings : insufficient_quota"+"\033[0m")


# peek embeddings
retrieved_embeds = iso_collection.peek(limit=1)
# print(retrieved_embeds)
print(len(retrieved_embeds['embeddings']))


# delete the collection
# vec_ops.delete_collection(collection_name="iso-standards")

# reset the vector database
# if vec_ops.reset_chroma():
#     print("Chroma has been reset.")



# QA 


from langchain.chains import ConversationChain
from langchain_openai import ChatOpenAI
from components.retrieve import Retriever
from components.memory import ChatMemory
from components.chain import Chainer

# Retriever
# Memory Choice
# Conversational Chain : ConversationalRetrievalChain configuration with Retriever and Memory Choice

# Moderation Chain
# Retrieval Chain configuration : with Moderation + ConversationalRetrievalChain


# Setup LLM and QA chain; set temperature low to keep hallucinations in check
LLM = ChatOpenAI(model_name="gpt-3.5-turbo-0125", temperature=0, streaming=False)

# Retriever : BaseRetrieval with compression
chroma_client = vec_ops.chroma_client()
retriever_obj = Retriever.retrieve(Retriever, chroma_client=chroma_client, collection_name=collection_name, embeddings=embed_func, use_compression=True) 

# Memory : ConversationBufferMemory
mem_instance = ChatMemory()
MEMORY = mem_instance.init_conv_buf_memory()

# Conversational Chains
chn_instance = Chainer()
conv_chain = chn_instance.retrieval_chain(retriever_obj, MEMORY, LLM)
flare_chain = chn_instance.retrieval_chain(retriever_obj, MEMORY, LLM, use_flare=True)
moderated_conv_chain = chn_instance.moderated_chain(retriever=retriever_obj, MEMORY=MEMORY, LLM=LLM, use_flare=False)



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

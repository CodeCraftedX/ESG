from components.loader import DataLoader
from components.database_ops import DBOps
from components.file_reader import get_files

"""
1- Load files from file system to Database and Server
2- Load files from Database for processing: without loaded status, all regardless of the status
3- Update files' status to LOADED 
4- Open these files and Read
5- Chunking of these files
6- Embedding generation of these files
7- 
x- Perform QA on these files
7- Delete these files from the database
"""


db_ops = DBOps()

""" 1 """
# get file paths
files = get_files(file_dir="data_to_load_from_2_db")
# load it in DB
for file in files:
    conn = db_ops.connection()
    db_ops.save_file_to_postgres(conn=conn, file_path=file, table_name="information", col_name="name")


""" 2 """
# loading only those without LOADED status
conn = db_ops.connection()
files_without_loaded_status = db_ops.get_all_file_paths(conn=conn, table_name="information", file_path_col="name", loaded_flag=False, file_status_col="status")

# loading all files irrespective of the LOADED status
conn = db_ops.connection()
all_files_in_database = db_ops.get_all_file_paths(conn=conn, table_name="information", file_path_col="name", loaded_flag=True, file_status_col="status")
print(len(all_files_in_database))


""" 3 """
# update_file_status 
files_on_server = ["media/ISO-22000_food.pdf", "media/ESG_2015_education.pdf", "media/ISO-13485_medical_devices.pdf", "media/iso-37001_anti_bribery.pdf"]
conn = db_ops.connection()
db_ops.update_file_status(conn=conn, file_paths=files_on_server, table_name="information", file_path_col="name", file_status_col="status")


""" Deletion """
# delete_file 
files_to_delete = ["ISO-22000_food.pdf", "ESG_2015_education.pdf", "ISO-13485_medical_devices.pdf", "iso-37001_anti_bribery.pdf"]
for _file in files_to_delete:
    db_ops.delete_file(file_name=_file, table_name="information", file_path_col="name")


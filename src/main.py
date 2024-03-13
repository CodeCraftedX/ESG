from components.data_loader import DataLoader
from components.database_ops import DBOps
from components.file_reader import get_files

# get file paths
files = get_files(file_dir="data_to_load_from_2_db")

for _ in files:
    print(_)

# load files to the database
# data_loader = DataLoader()
db_ops = DBOps()
db_ops.save_file_to_postgres(file_path=files[0], table_name='information', col_name='name')





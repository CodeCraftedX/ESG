from components.data_loader import DataLoader

# get file paths
data_loader = DataLoader()
files = data_loader.get_files(file_dir="data_to_load_from_2_db")

for _ in files:
    print(_)

# load files to the database
data_loader.load_2_db(files[0], table_name='information', col_name='name')





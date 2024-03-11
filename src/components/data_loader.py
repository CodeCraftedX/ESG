import os
from components.database_ops import DBOps

class DataLoader:
    """
    Contains methods for loading files from file system and loading them in memory
    using different loaders
    """
    @staticmethod
    def get_files(file_dir : str):
        """
        Returns file paths for files to be loaded from the passed directory.
        This is to load files from file system into Postgres
        """
        paths = []  # List to store file paths
        for root, dirs, files in os.walk(file_dir):
            for file in files:
                # Concatenate the directory and file name to form the full path
                path = os.path.join(root, file)
                paths.append(path)
        return paths

    @staticmethod
    def load_2_db(file_path : str, table_name : str, col_name : str,):
        """
        Adds a file to postgres.
        Only the file path is saved in the database, the file is saved on the server
        """
        try:
            # for db operations
            db_ops = DBOps()
            # save passed file to the database
            db_ops.save_file_to_postgres(file_path=file_path, table_name=table_name, col_name=col_name, save_to='media')
            # return
        except Exception as e:
            print(f"An error occurred: {e}")

import os


class DataLoader:
    """
    Contains methods to load data to and from database.
    """

    # def load_2_db(file_path : str, table_name : str, col_name : str, dbops_obj : object) -> None:
    #     """
    #     Adds a file to postgres.
    #     Only the file path is saved in the database, the file is saved on the server
        
    #     params:
    #         file_path : path of the file that needs to be addes/uploaded/saved to the database 
    #         table_name : name of the table in the database that contains the file information
    #         col_name : name of the column of table_name that contains the information about file's path on the server
    #         dbops_obj : Object of DBOps class. Needed to carryout database operations as coded in DBOps class
    #     returns:
    #         None
    #     """
    #     try:
    #         # save passed file to the database
    #         dbops_obj.save_file_to_postgres(file_path=file_path, table_name=table_name, col_name=col_name, save_to='media')
    #         # return
    #     except Exception as e:
    #         print(f"An error occurred: {e}")

    pass

"""
This file contains code for performing operations on PostgreSQL database
"""

import shutil
import psycopg2
import os
from pathlib import Path
from typing import List
from components.file_reader import get_files

class DBOps:
    """
    Contains methods for performing operations on the database.
    CRUD operation functions.
        Insert, Read, Update, and Delete a file or record.
    """
    def connection(self) -> psycopg2.extensions.connection:
        """
        Creates a database connection object and returns it to be used to perform DB operations. 
        """
        # connection string: PostgreSQL
        conn = psycopg2.connect(
                database = os.environ.get('db_database'),
                user = os.environ.get('db_user'),
                password = os.environ.get('db_password'),
                host = os.environ.get('db_host'),
                port = os.environ.get('db_port')
            )
        return conn

    def save_file_to_postgres(self, conn : psycopg2.extensions.connection, file_path : str, table_name : str, col_name : str, save_to="media") -> None:
        """
        Saves a passed file to Postgres. The file path is saved in the database, whereas the 
        file is saved on the server/file system in the directory passed into save_to parameter.

        params:
            conn : DB connection object for postgres and to be used to perform operations on DB.
            file_path : path of the file that is to be ADDED to the database.
            table_name : name of the table where the path of the incoming file is to be saved. This path which is being saved is the path of this file on the server file system.
            col_name : name of the column of the table, to which this file path is to be added/saved.
            save_to : Default to media directory on the server. This is where the incoming file is to be stored and its reference will be in the database table as passed in table_name.
        
        returns:
            None
        """
        try:
            # Connect to the PostgreSQL database
            conn = self.connection()
            cursor = conn.cursor()

            # extracting file name from file_path
            file_name = file_path.split(r"/").pop()
            print(f"Extracted File Name is: {file_name}")

            file_location = os.path.join(f"{save_to}", file_name)

            # check if a file with similar name already exists on the server
            files_on_the_server = get_files(file_dir=save_to)
            if file_location in files_on_the_server:
                raise Exception("\033[31m"+"Another file already exists with the same name."+"\033[0m")

            # Copy the file to the destination
            shutil.copy(file_path, file_location)

            # Insert the file path into the database
            cursor.execute(f"INSERT INTO {table_name} ({col_name}) VALUES (%s)", (file_location,))
            conn.commit()

            print("File saved successfully to PostgreSQL!")

        except (Exception, psycopg2.DatabaseError) as error:
            print("Error saving file to PostgreSQL:", error)

        finally:
            # Close the database connection
            if conn is not None:
                conn.close()


    def get_all_file_paths(self, conn : psycopg2.extensions.connection, table_name : str, file_path_col : str, loaded_flag : bool = False, file_status_col : str = "") -> List[str]:
        """
        Reads all the file paths in the database and return these paths as a list
        
        params:
            conn : DB connection object for postgres and to be used to perform operations on DB.
            table_name : name of the table that contains file information in the database.
            col_name : name of the columns. First contains file paths. Second contains information about the file being already loaded.
            loaded_flag : Boolean value. Default is False. If False, then the method loads only those files that do not have status LOADED set in the Database. 
                          If True, loads all files irrespective of the loaded status.
            file_status_col : The colum that contains the LOADED status of the file stored on the server file system.
        returns:
            List of file paths of the files stored on the server/file system
        """
        try:
            # if loaded_flag is not True i.e it's' False : Only load those records that 
            # do not have LOADED in their status column
            if not loaded_flag: 
                # open cursor to perform db operations
                conn = self.connection()
                cursor = conn.cursor()

                # query the db - fetching record
                cursor.execute(f"SELECT {file_path_col} FROM {table_name} WHERE {file_status_col} is NULL or {file_status_col} != 'LOADED'")
                records = cursor.fetchall()
                
                cursor.close()
                if conn is not None:
                    conn.close()

                return records
            
            else: # Load all the files irrespective of their LOADED status 
                # open cursor to perform db operations
                conn = self.connection()
                cursor = conn.cursor()

                # query the db - fetching records
                cursor.execute(f"SELECT {file_path_col} FROM {table_name}")
                records = cursor.fetchall()
                
                cursor.close()
                if conn is not None:
                    conn.close()

                return records
        
        except (Exception, psycopg2.DatabaseError) as e:
            print(e)    

        finally:
            # Close the database connection
            if conn is not None:
                conn.close()

    
    def update_file_status(self, conn : psycopg2.extensions.connection, file_paths : List[str], table_name : str, file_path_col : str, file_status_col : str) -> None:
        """
        Updates status of the passed files to 'LOADED' in the database.

        params:
            conn : DB connection object for postgres and to be used to perform operations on DB.
            file_paths : A list of file paths as stored in the database.
            table_name : name of the table in the DB that contains the file info.
            file_path_col : name of the column that contains file paths of the files on the server in this table.
            file_status_col : The colum that contains the LOADED status of the file stored on the server file system.
        returns:
            None
        """
        try:
            # open cursor to perform db operations
            conn = self.connection()
            cursor = conn.cursor()

            # update the status of the passed files
            for file in file_paths:
                sql = f"UPDATE {table_name} SET {file_status_col} = 'LOADED' WHERE {file_path_col} = %s"
                cursor.execute(sql, (file,))
                conn.commit()
            
            cursor.close()
            if conn is not None:
                conn.close()

        except (Exception, psycopg2.DatabaseError) as e:
            print(e)
        finally:
            # Close the database connection
            if conn is not None:
                conn.close()
    

    def delete_file(self, file_name : str, table_name : str, file_path_col : str) -> None:
        """
        Deletes the file from database and the server file system.
        The file path is searched in the database against the file_name passed as argument. 
        If found, then it is deleted first from the server then from the database table. 
        
        params:
            conn : DB connection object for postgres and to be used to perform operations on DB.
            file_name : the name (not complete path) of the file to be deleted from the database.
            table_name : name of the table in the DB that contains the file info.
            file_path_col : name of the column that contains file paths of the files on the server in this table.
        returns:
            None
        """
        # 1- Get the file path from database against the passed file_name
        # 2- Delete the file from the server file system
        # 3- Delete the file entry from the database
        conn = self.connection()
        file_paths = self.get_all_file_paths(conn=conn, table_name=table_name, file_path_col=file_path_col, loaded_flag=True)
        file_paths = [path[0] for path in file_paths]# path is a tuple, extracting paths from the tuple
        file_names = [path.split(r"/").pop() for path in file_paths] # file names separated out from complete path for checking if the passed file_name exists in the database
        
        # if the file is in the database  
        if file_name in file_names:
            file_index = file_names.index(file_name) # get its index in the list as it is to be found on same index in file_paths list to get its complete path on the server
            file = file_paths[file_index] # the path of the file on server
            print(f"{file_index} : {file_name} : {file}")           
            
            # Delete the file from the server
            try:
                os.remove(file)
                print(f"File {file_name} deleted successfully from server.")

            except (FileNotFoundError) as e:
                print(f"File {file_name} not found on the server. The record is still in the database.")
            except (Exception) as e:
                print(e)

            # Delete the file entry from the database
            try:
                conn = self.connection()
                cursor = conn.cursor()
                sql = f"DELETE FROM {table_name} WHERE {file_path_col} = %s"
                cursor.execute(sql, (file,))
                conn.commit()
                print(f"File {file_name} deleted successfully from database.")

                cursor.close()
                if conn is not None:
                    conn.close()

            except (Exception, psycopg2.DatabaseError) as e:
                print(e)
            finally:
                # Close the database connection
                if conn is not None:
                    conn.close()

        else:
            raise Exception("File with this name is not found in the database.")

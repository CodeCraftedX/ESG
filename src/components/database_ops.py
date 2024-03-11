
"""
This file contains code for performing operations on PostgreSQL database
"""

import shutil
import psycopg2
import os
import uuid
from decouple import AutoConfig

class DBOps:
    """
    Contains methods for performing operations on the database : data insertion, data fetching
    """

    def __init__(self) -> None:
        # connection string: PostgreSQL
        config = AutoConfig()
        self.conn = psycopg2.connect(
                database = os.environ.get('db_database'),
                user = os.environ.get('db_user'),
                password = os.environ.get('db_password'),
                host = os.environ.get('db_host'),
                port = os.environ.get('db_port')
            )

    def save_file_to_postgres(self, file_path, table_name, col_name, save_to="media"):
        """
        Saves a passed file to Postgres. The file path is saved in the database, whereas the 
        file is saved on the server/file system in the directory passed into save_to parameter
        """
        try:
            # Connect to the PostgreSQL database
            cursor = self.conn.cursor()

            # Generate a unique filename
            unique_filename = str(uuid.uuid4()) + os.path.splitext(file_path)[1]
            file_location = os.path.join(f"{save_to}", unique_filename)  # Modify this path accordingly

            # Copy the file to the destination
            shutil.copy(file_path, file_location)

            # Insert the file path into the database
            cursor.execute(f"INSERT INTO {table_name} ({col_name}) VALUES (%s)", (file_location,))
            self.conn.commit()

            print("File saved successfully to PostgreSQL!")

        except (Exception, psycopg2.DatabaseError) as error:
            print("Error saving file to PostgreSQL:", error)

        finally:
            # Close the database connection
            if self.conn is not None:
                self.conn.close()

    def read_files(self, col_name : str, table_name : str) -> list:
        """
        Fetches data of  from the database and returns it
        """
        conn = None
        try: 
            # open cursor to perform db operations
            cursor = self.conn.cursor()

            # query the db - fetching record
            cursor.execute("SELECT {col_name} FROM {table_name}")
            records = cursor.fetchall()
            
            cursor.close()
            if self.conn is not None:
                self.conn.close()

            return records
        
        except (Exception, psycopg2.DatabaseError) as e:
            print(e)    

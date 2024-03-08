"""
This file contains code for testing inter-container connection for
- esg container
- postgres container
- chroma db container
"""

# to handle the chroma DB error for old sqlite3 version
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')


import chromadb
import psycopg2
# from chromadb.config import Settings


# Chroma DB testing
chroma_client = chromadb.HttpClient(host="0.0.0.0", port = 8000)
print("The version of chroma DB is: ",chroma_client.get_version())


# Postgres DB testing

class DbOperation:
    """
    Contains methods for performing operations on the database : data insertion, data fetching
    """

    def fetch_data(self, conn_info : dict, sql : str) -> list:
        """
        Fetches data of leads from the database and returns it
        """
        conn = None
        try: 
            # connect to the existing db
            conn = psycopg2.connect(
                database = conn_info['database'],
                user = conn_info['user'],
                password = conn_info['password'],
                host = conn_info['host'],
                port = conn_info['port']
            )

            # open cursor to perform db operations
            cursor = conn.cursor()

            # query the db - fetching record
            cursor.execute(sql)
            records = cursor.fetchall()
            
            cursor.close()
            if conn is not None:
                conn.close()

            return records
        
        except (Exception, psycopg2.DatabaseError) as e:
            print(e)    




db_conn_info = {'database' : 'postgres', 'user' : 'postgres', 'password' : 'axiom123',
                      'host' : '0.0.0.0', 'port' : '5432'}


conn_info = db_conn_info
table_name = 'information'

data_fetcher = DbOperation()
sql = f"SELECT * FROM {table_name}"
fetched_data = data_fetcher.fetch_data(conn_info=conn_info, sql=sql)
print(fetched_data)


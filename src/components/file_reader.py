import os
from typing import List

def get_files(file_dir : str) -> List[str]:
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
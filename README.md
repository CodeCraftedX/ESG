# ESG

* Branches:
    - main
    - dev
    - other feature\module-based branches to be merged to dev once feature/module is completed and tested

* Chroma DB and Postgres are containerized.

* Directories:
    - data_to_load_from_2_db : for testing purposes, files that are added to postgres are here
    - media : postgres saves files in this directory and saves the path in its table
    - docs : documentation of the project, architecture diagram, other docs 
    - configs : contain configuration files 
    - experiments : contains code for running each experiment and saving its results
    - src : contains source code
    - src/components : 
        - data_loader
        - meta_extraction
        - chunker
        - vectorizer
        - vector_storing
        - retriever
        - agents
        - chustom_chains 
        - langfuse
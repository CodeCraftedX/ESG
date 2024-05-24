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
        - custom_chains 
        - langfuse

docker run -d -p 5433:5432 -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=postgres --name postgres16 -t postgres:16.0
docker run -p 8000:8000 --network=bridge --name chroma-db -e ALLOW_RESET=True chromadb/chroma

CREATE TABLE information (
    id SERIAL PRIMARY KEY,
    name VARCHAR(100),
    status VARCHAR(20)
);

INSERT INTO information (name, status) VALUES
('ESG_2015_education.pdf', 'LOADED'),
('ISO-22000_food.pdf', 'LOADED'),
('ISO-13485_mdeical_devices .pdf', 'LOADED'),
('iso-37001_anti_bribery.pdf', 'LOADED');

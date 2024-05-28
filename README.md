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

## Setup Databases

### Run the following commands to setup containers running postgres or chroma

Postgres
```bash
docker run -d -p 5433:5432 -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=postgres --name postgres16 -t postgres:16.0
```

Chromadb
```bash
docker run -p 8000:8000 --network=bridge --name chroma-db -e ALLOW_RESET=True chromadb/chroma
```

### Or use `docker compose`

Docker compose will have Adminer database management service included which could be accessed using URL `http://localhost:15433`. To setup containers using docker compose simply run this command in the ESG folder.

```bash
docker compose up
```

## Database Schema Definition

You could access the postgres using terminal or by visiting Adminer on URL `http://localhost:15433`. Once in Adminer you could simply execute postgresql commands.

```sql
CREATE TABLE information (
    id SERIAL PRIMARY KEY,
    name VARCHAR(100),
    status VARCHAR(20)
);
```

```sql
INSERT INTO information (name, status) VALUES
('/mnt/c/Users/Dell/Desktop/AxiomWorld/ESG/media/ESG_2015_education.pdf', 'LOADED'),
('/mnt/c/Users/Dell/Desktop/AxiomWorld/ESG/media/ISO-22000_food.pdf', 'LOADED'),
('/mnt/c/Users/Dell/Desktop/AxiomWorld/ESG/media/ISO-13485_medical_devices.pdf', 'LOADED'),
('/mnt/c/Users/Dell/Desktop/AxiomWorld/ESG/media/iso-37001_anti_bribery.pdf', 'LOADED');
```

Or if you want to use terminal based approach to access the postgres database to define schema inside the `postgres` database you need to run the following commands to get access to the database:

```bash
psql -h 0.0.0.0 -p 5433 -U postgres -d postgres
```

You will be then prompted to add password which you can change in .env file or use `postgres`. Once you gain access to the postgres database. You can use the above sql commands to create table.

## Testing with PyTest

```python
pytest src/test_pipelines.py
```

# Referencing Styles

### APA Style
In APA style, the reference list entry should look like this:

**Book with one author:**
```plaintext
Author, A. A. (Year). Title of work: Capital letter also for subtitle. Publisher.
```

**In-text citation:**
```plaintext
(Author, Year, p. Page Number)
```

**Example:**
```plaintext
Smith, J. (2020). The Art of Innovation: Lessons in Creativity from IDEO. HarperCollins.

(Smith, 2020, p. 45)
```

### MLA Style
In MLA style, the works cited entry should look like this:

**Book with one author:**
```plaintext
Author's Last Name, First Name. Title of Book. Publisher, Year of Publication.
```

**In-text citation:**
```plaintext
(Author's Last Name Page Number)
```

**Example:**
```plaintext
Smith, John. The Art of Innovation: Lessons in Creativity from IDEO. HarperCollins, 2020.

(Smith 45)
```

### Chicago Style
In Chicago style, the bibliography entry should look like this:

**Book with one author:**
```plaintext
Author's Last Name, First Name. Title of Book. Place of Publication: Publisher, Year of Publication.
```

**Footnote/endnote:**
```plaintext
Author's First Name Last Name, Title of Book (Place of Publication: Publisher, Year of Publication), page number.
```

**Example:**
```plaintext
Smith, John. The Art of Innovation: Lessons in Creativity from IDEO. New York: HarperCollins, 2020.

John Smith, The Art of Innovation: Lessons in Creativity from IDEO (New York: HarperCollins, 2020), 45.
```

### Example Paragraph Reference
Assuming you are referencing a specific paragraph from page 45 of John Smith's book "The Art of Innovation: Lessons in Creativity from IDEO" published in 2020 by HarperCollins, here’s how you would do it in each style:

**APA:**
```plaintext
(Smith, 2020, p. 45)
```

**MLA:**
```plaintext
(Smith 45)
```

**Chicago:**
```plaintext
John Smith, The Art of Innovation: Lessons in Creativity from IDEO (New York: HarperCollins, 2020), 45.
```

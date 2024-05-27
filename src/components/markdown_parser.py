from langchain_community.document_loaders.pdf import PyMuPDFLoader
import os
import markdown2
from llama_parse import LlamaParse  # pip install llama-parse

class MarkdownParser:
    
    def __change_extension(self, file_path, new_extension):
        base_name, _ = os.path.splitext(file_path)
        new_file_path = base_name + "." + new_extension
        return new_file_path
            
    # def read_pdf(self, file_path: str):
    #     if not os.path.isfile(file_path):
    #         raise FileNotFoundError(f"Couldn't find file with path {file_path}")

    #     # Convert to Markdown if not exists
    #     md_file = self.__change_extension(file_path, "md")
    #     print(md_file)
    #     if not os.path.isfile(md_file):
    #         doc = aw.Document(file_path)
    #         doc.save(md_file)
        
    #     print(markdown2.markdown(md_file))
    
    def parse_pdf(self, file_path: str):
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"Couldn't find file with path {file_path}")
        
        llama_cloud_ai_key = os.environ.get("LLAMA_CLOUD_API_KEY")
        parser = LlamaParse(
            api_key=llama_cloud_ai_key,  # you will need an API key, get it from https://cloud.llamaindex.ai/
            result_type="markdown"  # "markdown" and "text" are available
        )

        documents = parser.load_data(file_path) 
        print(documents)
        return documents
        
    def load_pdf(self, file_path: str):
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"Couldn't find file with path {file_path}")
        
        loader = PyMuPDFLoader(file_path)
        return loader.load()

if __name__ == "__main__":
    mp = MarkdownParser()
    # mp.read_pdf("media/ISO-22000_food.pdf")

    mp.parse_pdf("media/ISO-22000_food.pdf")
from langchain_core.prompts import PromptTemplate

class PromptTemplates:
    """
    Contains methods that return different prompt templates
    """
    
    @staticmethod
    def simple_prompt(cls, question: str, context: str) -> str:
        """
        You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know.
        Question: {question}
        Context: {context}
        Answer:
        """
        template = PromptTemplate(cls.simple_prompt.__doc__)
        return template.format(question=question, context=context)

    @staticmethod
    def concise_prompt(cls, question: str, context: str) -> str:
        """
        You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use minimum sentences and keep the answer concise.
        Question: {question}
        Context: {context}
        Answer:
        """
        template = PromptTemplate(cls.concise_prompt.__doc__)
        return template.format(question=question, context=context)

    @staticmethod
    def chat_history(cls, question: str, chat_history: str) -> str:
        """
        Combine the chat history and follow up question into a standalone question. Chat History: {chat_history}"
        Follow up question: {question}
        """
        template = PromptTemplate(cls.chat_history.__doc__)
        return template.format(question=question, chat_history=chat_history)
    
    @staticmethod
    def query_generation_prompt(cls, question: str, k: int = 4) -> str:
        """
        You are a helpful assistant that generates multiple search queries based on a single input query.
        Generate multiple search queries related to: {question}
        OUTPUT ({k} queries):
        """
        template = PromptTemplate(cls.query_generation_prompt.__doc__)
        return template.format(question=question, k=k)
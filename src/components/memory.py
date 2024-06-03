
from langchain_openai import OpenAI
from langchain_core.chat_history import BaseChatMessageHistory
from langchain.memory.chat_memory import BaseChatMemory
from langchain.memory.buffer import ConversationBufferMemory
from langchain.memory.buffer_window import ConversationBufferWindowMemory
from langchain.memory import ConversationSummaryMemory, ConversationSummaryBufferMemory
import os
from dotenv import load_dotenv
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

class ChatMemory:
    """
    Contains methods for different memory options.
    - Conversation Buffer Memory
    - Conversation Buffer Window Memory
    - Conversation Summary Memory
    - Conversation Summary Window Memory
    - Conversation KG Memory
    - Entity Memory : backed by a database 
    """

    @staticmethod
    def init_conv_buf_memory() -> BaseChatMemory:
        """
        Initialize the memory for contextual conversation.
        We are caching this, so it won't be deleted every time, we restart the server.
        """
        return ConversationBufferMemory(
            memory_key='chat_history',
            return_messages=True,
            output_key='answer'
        )

    @staticmethod
    def init_conv_buf_wind_memory(cls, k: int = 5) -> BaseChatMemory:
        """
        Takes into account only the last `k` interactions with LLM.
        e.g. if k = 5 it takes last 5 messages with the LLM.
        """
        return ConversationBufferWindowMemory(
            k=k,
            memory_key='chat_history',
            return_messages=True,
            output_key='answer'
        )

    @staticmethod
    def init_conv_summary_memory(cls, chat_memory: BaseChatMessageHistory = None) -> BaseChatMemory:
        """
        This creates the summary of the conversation over time with each interaction.
        However it can utilizes the old chat memory if provided as argument.
        This function checks for the OPENAI_API_KEY to call the LLM to summarize the conv.
        """ 
        # Ensuring that the OpenAI API Key is provided
        model_path="../../llm/BeenaSamuel/t5_cnn_daily_mail_abstractive_summarizer_v2"
        pipe = pipeline("summarization", model=model_path, tokenizer=model_path)
        hf = HuggingFacePipeline(pipeline=pipe)

        return ConversationSummaryMemory(
            llm=hf, # 
            memory_key='chat_history',
            chat_memory=chat_memory,
            return_messages=True,
            output_key='answer'
        )

    @staticmethod
    def init_conv_summary_wind_memory(cls, chat_memory: BaseChatMessageHistory = None, max_token_limit: int = 2000) -> BaseChatMemory:
        """
        Takes into account the max_token_limit provided as argument.
        Default for the LangChain is 2000 tokens but can be modified.
        This function checks for the OPENAI_API_KEY to call the LLM to summarize the conv.
        """
        # Ensuring that the OpenAI API Key is provided
        model_path="../../llm/BeenaSamuel/t5_cnn_daily_mail_abstractive_summarizer_v2"
        pipe = pipeline("summarization", model=model_path, tokenizer=model_path)
        hf = HuggingFacePipeline(pipeline=pipe)

        return ConversationSummaryBufferMemory(
            llm=hf,
            memory_key='chat_history',
            chat_memory=chat_memory,
            return_messages=True,
            output_key='answer'
        )
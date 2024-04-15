from langchain.memory import ConversationBufferMemory

class ChatMemory:
    """
    Contains methods for different memory options.
    - Conversation Buffer Window Memory
    - Conversation Summary Memory
    - Conversation Buffer Memory
    - Converation KG Memory
    - Entity Memory : backed by a database 
    """
    @staticmethod
    def init_conv_buf_memory():
        """
        Initialize the memory for contextual conversation.
        We are caching this, so it won't be deleted every time, we restart the server.
        """
        return ConversationBufferMemory(
            memory_key='chat_history',
            return_messages=True,
            output_key='answer'
        )

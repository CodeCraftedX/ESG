import os
from langfuse.callback import CallbackHandler

class LangFuseSingleton:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(LangFuseSingleton, cls).__new__(cls)

            secret_key = os.getenv('LANGFUSE_SECRET_KEY')
            public_key = os.getenv('LANGFUSE_PUBLIC_KEY')
            host = os.getenv('LANGFUSE_HOST', 'https://cloud.langfuse.com')  # Default to EU region if not specified

            if not secret_key or not public_key:
                raise ValueError("Environment variables LANGFUSE_SECRET_KEY and LANGFUSE_PUBLIC_KEY must be set")

            cls._instance.handler = CallbackHandler(
                secret_key=secret_key,
                public_key=public_key,
                host=host
            )
        return cls._instance

    def get_handler(self):
        return self.handler

# # Usage example
# langfuse_singleton = LangFuseSingleton()
# langfuse_handler = langfuse_singleton.get_handler()


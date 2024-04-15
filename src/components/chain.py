from langchain.chains import (
    ConversationalRetrievalChain,
    FlareChain,
    OpenAIModerationChain,
    SequentialChain,
)
from langchain.schema import BaseRetriever 
from langchain.chains.base import Chain
from langchain.memory import ConversationBufferMemory
from typing import Any

class Chainer:
    """
    Contains different LangChain chains
    """
    
    def retrieval_chain(
            self,
            retriever: BaseRetriever,
            MEMORY : ConversationBufferMemory,
            LLM : Any,
            max_tokens_limit : int | None = 4000,
            use_flare: bool = False,
        ) -> Chain:
        """
        Creates and configures a ConversationRetrievalChain OR a FlareChain and returns it.
        
        params:
            retriever : Retriever object such as BaseRetriever for VectorStore retriever.
            MEMORY : Memory holding scheme such as ConversationalBufferWindowMemory etc.
            LLM : LLM object instantiated using ChatOpenAI class and configured with temperature and model settings
            max_tokens_limit : Passing in a max_tokens_limit amount automatically truncates the tokens when prompting llm. Defaults to 4000.
            use_flare : An advanced retrieval technique/chain. Forward-Looking Active REtrieval augmented generation (FLARE), a generic method which iteratively uses a prediction of the upcoming sentence to anticipate future content, which is then utilized as a query to retrieve relevant documents to regenerate the sentence if it contains low-confidence tokens. 
        returns:
            Returns a ConversationalRetrievalChain configured with the passed parameter values.

        """
        output_key = 'response' if use_flare else 'answer'
        MEMORY.output_key = output_key

        params = dict(
            llm=LLM,
            retriever=retriever,
            memory=MEMORY,
            verbose=True,
            max_tokens_limit=max_tokens_limit,
        )

        if use_flare:
            # different set of parameters and init
            # unfortunately, have to use "protected" class
            return FlareChain.from_llm(
                **params
            )
        return ConversationalRetrievalChain.from_llm(
            **params
        )


    def moderated_chain(
            self, 
            retriever,
            MEMORY : ConversationBufferMemory,
            LLM : Any,
            max_tokens_limit : int | None = 4000,
            use_flare: bool = False,
        ) -> Chain:
        """
        Creates and returns a SequentialChain that contains two chains: 
        ConversationRetrievalChain and OpenAIModerationChain             
        
        params: 
            retriever : Retriever object such as BaseRetriever for VectorStore retriever.
            MEMORY : Memory holding scheme such as ConversationalBufferWindowMemory etc.
            LLM : LLM object instantiated using ChatOpenAI class and configured with temperature and model settings
            max_tokens_limit : Passing in a max_tokens_limit amount automatically truncates the tokens when prompting llm. Defaults to 4000.
            use_flare : An advanced retrieval technique/chain. Forward-Looking Active REtrieval augmented generation (FLARE), a generic method which iteratively uses a prediction of the upcoming sentence to anticipate future content, which is then utilized as a query to retrieve relevant documents to regenerate the sentence if it contains low-confidence tokens. 

        """
        main_chain = self.retrieval_chain(retriever=retriever, MEMORY=MEMORY, LLM=LLM, use_flare=use_flare)
        
        input_variables = ["user_input"] if use_flare else ["chat_history", "question"]
        moderation_input = "response" if use_flare else "answer"
        
        moderation_chain = OpenAIModerationChain(input_key=moderation_input)
        
        return SequentialChain(
            chains=[main_chain, moderation_chain],
            input_variables=input_variables
        )

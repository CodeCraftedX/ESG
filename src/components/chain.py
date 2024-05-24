from langchain.chains import (
    ConversationalRetrievalChain,
    FlareChain,
    OpenAIModerationChain,
    SequentialChain,
    LLMChain,
    StuffDocumentsChain
)
from langchain.memory.chat_memory import BaseChatMemory
from langchain.schema import BaseRetriever 
from langchain.chains.base import Chain
from langchain import memory
from typing import Any, Union
from langchain.prompts import PromptTemplate
from langchain_openai import OpenAI
from langchain_core.pydantic_v1 import BaseModel

class Chainer:
    """
    Contains different LangChain chains
    """
    
    def retrieval_chain(
            self,
            retriever: BaseRetriever,
            MEMORY: BaseChatMemory,
            LLM: BaseModel,
            max_tokens_limit: Union[int, None] = 4000,
            use_flare: bool = False,
        ) -> Chain:
        """
        Creates and configures a ConversationRetrievalChain OR a FlareChain and returns it.
        
        params:
            retriever: Retriever object such as BaseRetriever for VectorStore retriever.
            MEMORY: Memory holding scheme such as ConversationalBufferWindowMemory etc.
            LLM: LLM object instantiated using ChatOpenAI class and configured with temperature and model settings
            max_tokens_limit: Passing in a max_tokens_limit amount automatically truncates the tokens when prompting llm. Defaults to 4000.
            use_flare: An advanced retrieval technique/chain. Forward-Looking Active REtrieval augmented generation (FLARE), a generic method which iteratively uses a prediction of the upcoming sentence to anticipate future content, which is then utilized as a query to retrieve relevant documents to regenerate the sentence if it contains low-confidence tokens.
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
            return_source_documents=True  # Ensure the chain returns source documents
        )

        if use_flare:
            # Different set of parameters and init
            return FlareChain.from_llm(**params)

        # Create the prompt for generating questions
        document_prompt = PromptTemplate(
            input_variables=["page_content"],
            template="{page_content}"
        )

        # Combine documents chain
        template = (
            "Combine the chat history and follow-up question into "
            "a standalone question. Chat History: {chat_history} "
            "Follow-up question: {question}"
        )
        prompt = PromptTemplate.from_template(template)
        llm = OpenAI()  # Ensure this is the correct way to instantiate your LLM
        llm_chain = LLMChain(llm=llm, prompt=prompt)

        combine_docs_chain = StuffDocumentsChain(
            llm_chain=llm_chain,
            document_prompt=document_prompt,
            document_variable_name="chat_history"
        )

        conv_retrieval_chain = ConversationalRetrievalChain(
            question_generator=llm_chain,
            retriever=retriever,
            combine_docs_chain=combine_docs_chain,
            return_source_documents=True,
            return_generated_question=True
        )

        return conv_retrieval_chain.from_llm(**params)

    def moderated_chain(
            self, 
            retriever: BaseRetriever,
            MEMORY : BaseChatMemory,
            LLM : BaseModel,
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

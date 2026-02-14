import os
import ssl
import certifi
from dotenv import load_dotenv
from langchain_aws import ChatBedrock
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from .session_store import SessionStore

class LLMHandler:
    """
    Handler class for the bedrock LLM interactions
    """
    def __init__(self):
        """ Initialize llm handler with environment configuration."""
        session = SessionStore()
        self.model_name = session.model_name
        self.aws_region = session.aws_region
        #initialise the LLM instance
        self.llm = self._create_bedrock_llm()

    def _create_bedrock_llm(self):
        """Create and return a Bedrock LLM instance."""
        # Create Bedrock chat instance
        bedrock = ChatBedrock(
            model_id=self.model_name,
            region_name=self.aws_region,
            model_kwargs={
                "temperature": 0.1,
                "max_tokens": 2048
            },
        )
        return bedrock
    
    def invoke(self, prompt: str, context: str = None) -> str:
        """Invoke the LLM with a prompt and optional context, return the response."""
        # Create system message
        system_message = "You are a helpful AI assistant."
        if context:
            system_message = f"You are a helpful AI assistant. Use the provided context to answer questions.\n\nCONTEXT:\n{context}"
        
        # Create a chat prompt template
        chat_prompt = ChatPromptTemplate.from_messages([
            ("system", system_message),
            ("human", "{input}")
        ])

        # Format the prompt
        formatted_prompt = chat_prompt.format(input=prompt)

        # Invoke the LLM
        response = self.llm.invoke([HumanMessage(content=formatted_prompt)])

        # Return the response content
        return response.content

    def get_model_info(self):
        """Return the model information."""
        return {"model_name": self.model_name, "aws_region": self.aws_region}

    def get_response(self, user_input: str) -> str:
        """Get a response from the LLM for the given user input."""
        return self.invoke(user_input)

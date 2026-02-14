import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# API key should be set via environment variables, not hardcoded
# Set OPENAI_API_KEY in your .env file

# Instantiate the ChatOpenAI model
llm = ChatOpenAI(
    model="gpt-4",  # or "gpt-3.5-turbo" for faster/cheaper responses
    temperature=0.7,  # Controls randomness: 0 = deterministic, 1 = most random
    max_tokens=500,  # Maximum length of the response
)


# Simple usage example
if __name__ == "__main__":
    messages = [
        SystemMessage(content="You are a helpful AI assistant."),
        HumanMessage(content="Hello, how are you?"),
    ]
    response = llm.invoke(messages)
    print("response:", response.content )
    
import os
import ssl
import certifi
from dotenv import load_dotenv

class SessionStore:

    """class to manage the session data for LLM interaction
    """

    def __init__(self):
        """Initialize session store with environment configuration"""
        load_dotenv()
        self.model_name = os.getenv("MODEL_NAME")
        self.aws_region = os.getenv("AWS_REGION")   
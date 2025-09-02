import os
import logging
from typing import Any, Dict, Optional
import google.generativeai as genai
from langchain.memory import ConversationBufferMemory
from langchain.llms.base import LLM
from langchain.callbacks.manager import CallbackManagerForLLMRun
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("app.log")
    ]
)

class GenAIWrapper(LLM):
    """Wrapper for Google Generative AI to make it LangChain-compatible."""
    
    model_name: str = "gemini-1.5-flash"
    temperature: float = 0.5
    
    def __init__(self, model_name: str = "gemini-1.5-flash", temperature: float = 0.5):
        super().__init__()
        self.model_name = model_name
        self.temperature = temperature
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the Gemini model."""
        try:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY environment variable is not set.")
            
            genai.configure(api_key=api_key)
            generation_config = {"temperature": self.temperature}
            self._model = genai.GenerativeModel(self.model_name, generation_config=generation_config)
            logging.info(f"Initialized Gemini model: {self.model_name}")
        except Exception as e:
            logging.error(f"Error initializing Gemini model: {e}")
            raise
    
    def _call(self, prompt: str, stop: Optional[list] = None) -> str:
        """Call the Gemini model with the provided prompt."""
        try:
            response = self._model.generate_content(prompt)
            return response.text
        except Exception as e:
            logging.error(f"Error calling Gemini model: {e}")
            raise
    
    @property
    def _llm_type(self) -> str:
        return "google_generative_ai"


class BaseAgent:
    """Base class for all agents in the system."""
    
    def __init__(self, model_name: str = "gemini-1.5-flash", temperature: float = 0.5):
        """Initialize the base agent with a model and memory."""
        self.llm = GenAIWrapper(model_name=model_name, temperature=temperature)
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        logging.info(f"Initialized {self.__class__.__name__} with model {model_name}")
    
    def format_prompt(self, prompt_template: str, **kwargs) -> str:
        """Format a prompt template with the provided kwargs."""
        try:
            formatted_prompt = prompt_template.format(**kwargs)
            return formatted_prompt
        except KeyError as e:
            logging.error(f"Missing key in prompt formatting: {e}")
            raise
        except Exception as e:
            logging.error(f"Error formatting prompt: {e}")
            raise
    
    def get_response(self, prompt: str) -> str:
        """Get a response from the model for the given prompt."""
        try:
            response = self.llm(prompt)
            
            # Save to memory
            self.memory.save_context({"input": prompt}, {"output": response})
            
            return response
        except Exception as e:
            logging.error(f"Error getting response from model: {e}")
            raise
            
    def reset_memory(self):
        """Reset the agent's memory."""
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        logging.info(f"Reset memory for {self.__class__.__name__}")

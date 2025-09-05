import os
import yaml
import google.generativeai as genai
from mcp_agent.workflows.llm.augmented_llm_base import AugmentedLLM

class GeminiAugmentedLLM(AugmentedLLM):
    """An AugmentedLLM implementation for Google's Gemini models."""

    def __init__(self, model: str = "gemini-pro", api_key: str = None, **kwargs):
        """
        Initializes the GeminiAugmentedLLM.

        Args:
            model: The name of the Gemini model to use.
            api_key: The API key for the Gemini API. If not provided, it will
                     be read from the GEMINI_API_KEY environment variable or
                     mcp_agent.secrets.yaml.
            **kwargs: Additional arguments for the base class.
        """
        super().__init__(**kwargs)
        self.model = model
        # Prioritize the provided api_key, then environment variables, then the config file.
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

        if not self.api_key and os.path.exists("mcp_agent.secrets.yaml"):
            with open("mcp_agent.secrets.yaml", "r", encoding="utf-8") as f:
                secrets = yaml.safe_load(f)
            self.api_key = secrets.get("gemini", {}).get("api_key")

        if not self.api_key:
            raise ValueError("Gemini API key not found. Please provide it as an argument, set the GEMINI_API_KEY environment variable, or add it to mcp_agent.secrets.yaml.")

        genai.configure(api_key=self.api_key)
        self.llm = genai.GenerativeModel(self.model)

    def complete(self, prompt: str, **kwargs) -> str:
        """
        Generates a synchronous completion for the given prompt.

        Args:
            prompt: The prompt to send to the model.
            **kwargs: Additional arguments for the generate_content method.

        Returns:
            The generated text response.
        """
        try:
            response = self.llm.generate_content(prompt, **kwargs)
            return response.text
        except Exception as e:
            print(f"Error during Gemini API call: {e}")
            return ""

    async def acomplete(self, prompt: str, **_kwargs) -> str:
        """
        Generates an asynchronous completion for the given prompt.

        Args:
            prompt: The prompt to send to the model.
            **_kwargs: Additional arguments (currently unused).

        Returns:
            The generated text response.
        """
        try:
            response = await self.llm.generate_content_async(prompt)
            return response.text
        except Exception as e:
            print(f"Error during async Gemini API call: {e}")
            return ""

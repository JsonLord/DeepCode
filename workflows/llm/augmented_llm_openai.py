import os
import yaml
from openai import AsyncOpenAI
from mcp_agent.workflows.llm.augmented_llm_base import AugmentedLLM

class OpenAIAugmentedLLM(AugmentedLLM):
    """An AugmentedLLM implementation for OpenAI's models and compatible endpoints."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str = None, base_url: str = None, **kwargs):
        """
        Initializes the OpenAIAugmentedLLM.

        Args:
            model: The name of the OpenAI model or compatible model to use.
            api_key: The API key for the OpenAI API. If not provided, it will
                     be read from the OPENAI_API_KEY environment variable or
                     mcp_agent.secrets.yaml.
            base_url: The base URL for the OpenAI API or a compatible endpoint.
                      If not provided, it will be read from the OPENAI_BASE_URL
                      environment variable or mcp_agent.secrets.yaml.
            **kwargs: Additional arguments for the base class.
        """
        super().__init__(**kwargs)
        self.model = model
        # Prioritize provided arguments, then environment variables, then the config file.
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")

        if not self.api_key and os.path.exists("mcp_agent.secrets.yaml"):
            with open("mcp_agent.secrets.yaml", "r", encoding="utf-8") as f:
                secrets = yaml.safe_load(f)
            self.api_key = secrets.get("openai", {}).get("api_key")
            if not self.base_url:
                self.base_url = secrets.get("openai", {}).get("base_url")

        if not self.api_key:
            raise ValueError("OpenAI API key not found. Please provide it as an argument, set the OPENAI_API_KEY environment variable, or add it to mcp_agent.secrets.yaml.")

        self.llm = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)

    async def acomplete(self, prompt: str, **kwargs) -> str:
        """
        Generates an asynchronous completion for the given prompt.

        Args:
            prompt: The prompt to send to the model.
            **kwargs: Additional arguments for the create method.

        Returns:
            The generated text response.
        """
        try:
            response = await self.llm.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error during OpenAI API call: {e}")
            return ""

import os
import yaml
from anthropic import AsyncAnthropic
from mcp_agent.workflows.llm.augmented_llm_base import AugmentedLLM

class AnthropicAugmentedLLM(AugmentedLLM):
    """An AugmentedLLM implementation for Anthropic's Claude models."""

    def __init__(self, model: str = "claude-3-5-sonnet-20240620", api_key: str = None, **kwargs):
        """
        Initializes the AnthropicAugmentedLLM.

        Args:
            model: The name of the Claude model to use.
            api_key: The API key for the Anthropic API. If not provided, it will
                     be read from the ANTHROPIC_API_KEY environment variable or
                     mcp_agent.secrets.yaml.
            **kwargs: Additional arguments for the base class.
        """
        super().__init__(**kwargs)
        self.model = model
        # Prioritize the provided api_key, then environment variables, then the config file.
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")

        if not self.api_key and os.path.exists("mcp_agent.secrets.yaml"):
            with open("mcp_agent.secrets.yaml", "r", encoding="utf-8") as f:
                secrets = yaml.safe_load(f)
            self.api_key = secrets.get("anthropic", {}).get("api_key")

        if not self.api_key:
            raise ValueError("Anthropic API key not found. Please provide it as an argument, set the ANTHROPIC_API_KEY environment variable, or add it to mcp_agent.secrets.yaml.")

        self.llm = AsyncAnthropic(api_key=self.api_key)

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
            response = await self.llm.messages.create(
                model=self.model,
                max_tokens=4096,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )
            return response.content[0].text
        except Exception as e:
            print(f"Error during Anthropic API call: {e}")
            return ""

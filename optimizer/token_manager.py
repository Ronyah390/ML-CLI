import tiktoken

# Default encoder for OpenAI models (cl100k_base is used by most modern models)
ENCODING_NAME = "cl100k_base"

# Hard limits for API agents
BUDGETS = {
    "openrouter": 500,     # Max output tokens
    "agentrouter": 800,    # Max output tokens
    "tokenrouter": None,   # Auto-optimizes itself
}

class TokenManager:
    def __init__(self):
        try:
            self.encoder = tiktoken.get_encoding(ENCODING_NAME)
        except Exception:
            self.encoder = tiktoken.get_encoding("gpt-3.5-turbo")
            
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0

    def count_tokens(self, text: str) -> int:
        """Counts the number of tokens in a string using tiktoken."""
        if not text:
            return 0
        return len(self.encoder.encode(text))

    def record_usage(self, agent_name: str, input_text: str, output_text: str, model_name: str = None) -> dict:
        """Records token usage and calculates approximate cost (USD)."""
        input_tokens = self.count_tokens(input_text)
        output_tokens = self.count_tokens(output_text)
        
        # Approximate pricing per 1K tokens:
        # OpenRouter/AgentRouter/TokenRouter pricing:
        # We can assume a default average cost if model is unspecified, 
        # or calculate based on model. Let's do $0.0015 / 1K input, $0.002 / 1K output as standard reference.
        input_rate = 0.0015 / 1000
        output_rate = 0.002 / 1000
        
        # If model is DeepSeek/Mistral, we can adjust:
        if model_name:
            mn = model_name.lower()
            if "deepseek" in mn:
                input_rate = 0.00014 / 1000
                output_rate = 0.00028 / 1000
            elif "mistral" in mn:
                input_rate = 0.0002 / 1000
                output_rate = 0.0006 / 1000

        cost = (input_tokens * input_rate) + (output_tokens * output_rate)
        
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_cost_usd += cost
        
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost
        }

    def reset(self):
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0

    def get_max_output_tokens(self, agent_name: str) -> int:
        return BUDGETS.get(agent_name.lower(), None)

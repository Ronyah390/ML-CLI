from abc import ABC, abstractmethod

class BaseAgent(ABC):
    """Abstract base class representing an agent in the TriBrain system."""
    
    @abstractmethod
    async def call(self, prompt: str, **kwargs) -> dict:
        """Executes the agent with the given prompt.
        
        Returns a dict:
        {
            "agent": str,       # Agent identifier (e.g. openrouter, tokenrouter2)
            "output": str,      # Generated text response
            "cost": float,      # Calculated cost in USD
            "success": bool     # Execution status flag
        }
        """
        pass

from typing import List, Dict

class LLM(object):
    def setup_model(self, *args):
        """
        This function should set up the model for the agent.
        """
        return NotImplemented
    
    def get_response(self, messages : List[Dict[str, str]]) -> str:
        """
        This function should return the response from the model.
        """
        return NotImplemented
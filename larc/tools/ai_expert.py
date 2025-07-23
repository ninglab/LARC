from admet_ai import ADMETModel
from .base import Tool
from rdkit import Chem
from ..evaluators.base import Evaluator

class AIExpert(Tool):
    def sys_msg(self):
        return """You are an expert chemist.  Your task is to answer the following question to the best of your ability given your expert knowledge."""
    
    def __call__(self, agent : Evaluator, *args):
        """Asks a self-contained question of an AI chemistry expert, for instance, to infer reaction conditions or reagents not listed in the reaction, or to get information not available from the other tools. 
        Include all relevant details, including reaction information and SMILES strings."""
        question = ",".join(args)
        resp = agent.get_response([{"role": "system", "content": self.sys_msg()}, {"role": "user", "content": question}])
        return resp
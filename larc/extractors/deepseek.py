from ..llms.base import LLM
import json
import re
import numpy as np

sysmsg = """You are an expert prompt analyst.
Identify the product SMILES and constraint in the following user prompt for retrosynthesis planning:
**User Prompt:** {user_prompt}

Output your response as a JSON object with 2 fields, "product" and "constraint".
Phrase the constraint as a simple, general guideline that can be evaluated for each individual reaction in the synthesis plan.
Be concise and avoid unnecessary details.  Do not try to perform any retrosynthesis analysis, you are only extracting information from the prompt.
"""

class Extractor(LLM):
    def __init__(self):
        self.setup_model()
        self.weights = []
        self.constraints = []
        self.product = ""
    
    def assign_weights(self, importances):
        self.weights = np.array(importances) / 10
        return self.weights
    
    def sysmsg(self):
        return sysmsg

    def __call__(self, prompt):
        resp = self.get_response([{"role": "user", "content": self.sysmsg().format(user_prompt=prompt)}])
        print(resp+"\n====================")
        try:
            respjson = json.loads(resp)
        except:
            code_block = re.findall(r"```(.*)```", resp.replace("```json", "```"), re.DOTALL)[-1]
            respjson = json.loads(code_block)
        self.product = respjson["product"]
        self.constraints = [(respjson["constraint"], respjson["constraint"])]
        importances = [10]
        self.assign_weights(importances)
        return self.constraints, self.weights, self.product

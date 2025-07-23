from ..llms.base import LLM
import xml.etree.ElementTree as ET
import re
import numpy as np

sysmsg = """Extract the product and constraints from the user prompt and format them as XML.
Exclude any constraints that would already be satisfied by a general-purpose synthesis planner.
For instance, constraints about shortest path or fewest steps should not be included.
If multiple constraints are given, combine them into one constraint.

Assign a value 1-10 to each of these constraints based on their importance to the user, where 10 is most important and 1 is least important.  Keep in mind that constraints may be equally important.

Your answer should be formatted as XML using the following format:
<synthesis>
<product>(SMILES string of the desired product)</product>
<constraints>
<constraint>
<title>(short title for the constraint)</title>
<importance>(number between 1 and 10)</importance>
<evaluation>(a detailed description of the constraint and what must be checked to ensure the constraint is satisfied.  Do not comment on importance or strictness here.)</evaluation>
</constraint>
</constraints>
</synthesis>
"""

class Extractor(LLM):
    def __init__(self):
        self.setup_model()
        self.weights = []
        self.constraints = []
        self.product = ""

    def xmlparse(self, xml):
        root = ET.fromstring(xml)
        constraints = []
        importances = []
        product = root.find("product").text
        for constraint in root.find("constraints").findall("constraint"):
            title = constraint.find("title").text
            importance = int(constraint.find("importance").text)
            evaluation = constraint.find("evaluation").text
            constraints.append((title, evaluation))
            importances.append(importance)
        return constraints, importances, product
    
    def assign_weights(self, importances):
        self.weights = np.array(importances) / 10
        return self.weights
    
    def sysmsg(self):
        return sysmsg

    def __call__(self, prompt):
        resp = self.get_response([{"role": "system", "content": self.sysmsg()}, {"role": "user", "content": prompt}])
        print(resp+"\n====================")
        respxml = re.findall(r"(<synthesis>.*</synthesis>)", resp.replace("```xml", "").replace("`", ""), re.DOTALL)[0]
        print(respxml)
        self.constraints, importances, self.product = self.xmlparse(respxml)
        self.assign_weights(importances)
        return self.constraints, self.weights, self.product

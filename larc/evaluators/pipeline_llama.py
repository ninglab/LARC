from typing import List, Dict, Any, Tuple
import re
from ..llms.base import LLM
from ..utils.tool_parser import ToolParser
from .base import Evaluator as BaseEvaluator

plan_msg = """You are an expert chemist evaluating a reaction. Your task is to use tools to determine if the user's provided reaction SMILES (reactants>>product) satisfies only the following constraint:

To help you evaluate the constraint, you may use any of the following tools:
 - AIExpert(question): Asks a self-contained question of an AI chemistry expert to get information not available from the other tools or infer reaction conditions (e.g. catalysts, temperature, etc.).
 - Carcinogenicity(SMILES1, SMILES2, ...): returns a probabilistic score for each molecule indicating whether the provided SMILES represents a carcinogenic molecule. Can be called with one or more molecules; batching improves efficiency.
 - Pyrophoricity(SMILES1, SMILES2, ...): returns a score for each molecule indicating the Tanimoto similarity between the provided SMILES and its nearest neighbor on an authoritative list of pyrophoric substances (materials that spontaneously ignite in air or water). A score of 1.000 indicates the substance is on the list. Can be called with one or more molecules. The term "pyrophoric" includes water-reactive substances, as these may ignite in air due to the presence of water vapor.
 - Similarity(SMILES1, SMILES2): returns a similarity between exactly 2 molecules, represented by SMILES.

Create a plan of the actions you would take to evaluate this specific constraint for any user-provided reaction. Use as few actions as possible to evaluate the constraint, it is acceptable to use a single action. Explicitly identify actions taken using the following template:

```custom
Action(comma-separated action inputs)
Action(comma-separated action inputs)
...
```

Action must be one of: AIExpert, Carcinogenicity, Pyrophoricity, Similarity.

In place of actual inputs, place descriptions of the values you would use. Be efficient and use only the tools necessary.
Then, reate a rubric for assigning a score of 1-5 where 5 is assigned if the constraint is completely satisfied and 1 is assigned if the constraint is completely violated.

Constraint: **{constraint}**
"""

implementation_msg = """User-provided reaction:
Reactants:
{reactants}
Product: `{product}`

When multiple reactants are present, they are separated by dots.

Fill in your plan with the specific inputs for this reaction. Format your actions using the following format, one per line, with inputs wrapped in quotes:
```custom
Action("ActionInput1", "ActionInput2", ...)
Action("ActionInput1", "ActionInput2", ...)
...
```
Do not include any other information.  Await the results."""

class Evaluator(BaseEvaluator):
  in_context_examples = []
  def __init__(self, constraint, tools=None, **kwargs):
    self.tools = tools
    self.constraint = constraint
    self.setup_model()
    self.kwargs = kwargs
    self.answer = None
    self.plan_messages = [{"role": "user", "content": self.plan_msg()}]
    self.plan_phase = False
    self.parser = ToolParser(self.tools, action=False, code=True)
    self.parser.parser_setup()

  def plan_msg(self):
    """
    This function should return the system message.
    """
    return plan_msg.format(constraint=self.constraint)
  
  def implement_msg(self, reactant_SMILES, product_SMILES):
    """
    This function should return the system message.
    """
    reactants = "\n - ".join(["`"+r+"`" for r in reactant_SMILES.split(".")])
    return implementation_msg.format(reactants=reactants, product=product_SMILES)
  
  def execute_actions(self, actionblock):
    """
    This function should parse the actions from the code block.
    """
    return self.parser.execute(self, actionblock)

  def __call__(self, rxn, max_iter=-1, verbose=False) -> Tuple[float, List[Dict[str, str]], List[Dict[str, Any]]]:
    self.tool_log = []
    if not self.plan_phase:
      self.plan = self.get_response(self.plan_messages)
      self.plan_messages += [{"role": "assistant", "content": self.plan}]
      self.plan_phase = True
    reactants, product = rxn.split(">>")
    self.messages = self.plan_messages
    self.messages += [{"role": "user", "content": self.implement_msg(reactants, product)}]
    results = ""
    try:
      resp = self.get_response(self.messages)
      resp = resp.replace("**", "")
      if verbose: print(resp)
      self.messages += [{"role": "assistant", "content": resp}]
      resp = resp.replace("```custom", "```").replace("```python", "```")
      if "```" not in resp:
        try:
          results = self.execute_actions("```"+resp+"```")
        except Exception as e:
          results = "Error. No code block found in response.  Please provide a code block with your actions in the following format:\n```custom\nActionName(ActionInput1, ActionInput2, ...)\nActionName(ActionInput1, ActionInput2, ...)\n...\n```"
          self.messages += [{"role": "user", "content": results}]
          resp = self.get_response(self.messages)
          resp = resp.replace("**", "")
          resp = resp.replace("```python", "```").replace("```custom", "```")
          self.messages += [{"role": "assistant", "content": resp}]
          if "```" not in resp:
            raise Exception("No code block found in response.")
      if results == "":
        actionblock = re.findall(r"(```.*```)", resp, re.DOTALL)[-1]
        results = self.execute_actions(actionblock)
    except Exception as e:
      results = str(e)+"\n\n"
      raise e
    results += "Analyze these results and provide your final score. Use the following format: Reasoning: (your analysis)\nAnswer: N\n\nwhere N is between 1 and 5."
    self.messages += [{"role": "user", "content": results}]
    if verbose: print(results)
    resp = self.get_response(self.messages)
    resp = resp.replace("**", "")
    if verbose: print(resp)
    self.messages += [{"role": "assistant", "content": resp}]
    try:
      self.answer = float(re.findall(r"Answer:.*([\-\+0-9\.]+).*", resp, re.DOTALL)[-1].replace("\n", "").replace(" ", ""))
      self.tool_log.append({
        "tool": "Answer",
        "inputs": [self.answer]
      })
    except Exception as e:
      self.messages += [{"role": "user", "content": "Error. Invalid Answer format. Please provide an score between 1 and 5. Example:\nAnswer: 3"}]
      self.answer = -1
    return self.answer, self.messages, self.tool_log

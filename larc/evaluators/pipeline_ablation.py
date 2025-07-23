from typing import List, Dict, Any, Tuple
import re
from ..llms.base import LLM
from ..utils.tool_parser import ToolParser
from .base import Evaluator as BaseEvaluator

planmsg = """You are an expert chemist assisting in retrosynthesis planning. You aim to determine if the user's provided reaction (reactants>>product) satisfies the following constraint:

{constraint}

Note that there may be reagents omitted from the user's provided reaction.

To help you answer the user question, you have access to these tools:
 - AIExpert(question): Asks a self-contained question of an AI chemistry expert, for instance, to infer reaction conditions or reagents not listed in the reaction, or to get information not available from the other tools. Include all relevant details, including reaction information and SMILES strings.
 - Answer(value): Answer with a score of 1-5 based on only the constraint above is satisfied, where 5 is completely satisfied and 1 is not at all satisfied. Keep in mind these scores will be used to prioritize further planning.

Create a plan of the actions you would take to evaluate this specific constraint for any user-provided reaction. Explicitly identify actions taken using the following template:

Action: ActionName(ActionInput)

In place of actual inputs, place descriptions of the values you would use. Use only the tools necessary. Think step by step.
"""

implement_msg = """
You are an expert chemist assisting in retrosynthesis planning. You aim to determine if the user's provided reaction (reactants>>product) satisfies the following constraint:

{constraint}

To help you answer the user question, you have access to these tools:
 - Answer(value): Answer with a score of 1-5 based on only the constraint above is satisfied, where 5 is completely satisfied and 1 is not at all satisfied. Keep in mind these scores will be used to prioritize further planning.

In one response, specify all of the actions you would take to gather the necessary information to evaluate the user's reaction. Follow this plan:

{plan}

Follow the plan step by step.
Replace all references to the AIExpert tool with your own expert chemistry knowledge on the user's reaction.
Keep in mind there may be multiple correct answers to each question (e.g. multiple ways to catalyze a reaction), and you should discuss every possibility in detail.
Reactants and products provided by the user should be considered required for the reaction, changing these would be considered a different reaction.

Using your expert knowledge, please provide a final score for the reaction using ```Answer(X)```, where X is your score between 1-5 on only this constraint.
Do not worry about any other constraints, as we may assess these separately.
"""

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
    return planmsg.format(constraint=self.constraint)
  
  def implement_msg(self):
    """
    This function should return the system message.
    """
    return implement_msg.format(constraint=self.constraint, plan=self.plan)
  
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
    self.messages = [{"role": "system", "content": self.implement_msg()}, {"role": "user", "content": "`"+rxn+"`"}]
    # try:
    #   resp = self.get_response(self.messages)
    #   if verbose: print(resp)
    #   self.messages += [{"role": "assistant", "content": resp}]
    #   resp = resp.replace("```python", "```")
    #   if "```" not in resp:
    #     raise Exception("No code block found in response.")
    #   actionblock = re.findall(r"(```.*```)", resp, re.DOTALL)[-1]
    #   results = self.execute_actions(actionblock)
    # except Exception as e:
    #   results = str(e)+"\n\n"
    # results += "Given this information, please provide a final score for the reaction using ```Answer(X)```, where X is your score between 1-5 on only this constraint:\n{constraint}\nDo not worry about any other constraints, as we may assess these separately.".format(constraint=self.constraint)
    # self.messages += [{"role": "user", "content": results}]
    # if verbose: print(results)
    # resp = self.get_response(self.messages)
    # if verbose: print(resp)
    # self.messages += [{"role": "assistant", "content": resp}]
    try:
      resp = self.get_response(self.messages)
      self.answer = float(re.findall(r"`.*Answer\((.*)\).*`", resp, re.DOTALL)[-1].replace("\n", ""))
      self.tool_log.append({
        "tool": "Answer",
        "inputs": [self.answer]
      })
    except:
      self.messages += [{"role": "user", "content": "Error. Invalid Answer format. Please provide an score between 1-5. Example: ```Answer(3)```"}]
      self.answer = -1
    self.messages = self.plan_messages + self.messages
    return self.answer, self.messages, self.tool_log

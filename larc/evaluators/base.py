from typing import List, Dict, Any, Tuple
import re
from ..llms.base import LLM

sysmsg = """You are an expert chemist assisting in retrosynthesis planning.  You aim to determine if the user's provided reaction (reactants>>product) satisfies the following constraint:

{constraint}

Note that there may be reagents omitted from the user's provided reaction.

To help you answer the user question, you have access to these tools:
 - Carcinogenicity(SMILES1, SMILES2, ...): returns a probabilistic score for each molecule indicating whether the provided SMILES represents a carcinogenic molecule. Can be called with one or more molecules; batching improves efficiency.
 - Pyrophoricity(`SMILES1`, `SMILES2`, ...): returns a score for each molecule indicating the Tanimoto similarity between the provided SMILES and its nearest neighbor on an authoritative list of pyrophoric substances (materials that spontaneously ignite in air or water). A score of 1.000 indicates the substance is on the list. Can be called with one or more molecules. The term "pyrophoric" includes water-reactive substances, as these may ignite in air due to the presence of water vapor.
 - Similarity(SMILES1, SMILES2): returns a similarity between exactly 2 molecules, represented by SMILES.
 - AIExpert(question): Asks a self-contained question of an AI chemistry expert, for instance, to infer reaction conditions or reagents not listed in the reaction, or to get information not available from the other tools. Include all relevant details, including reaction information and SMILES strings.
 - Answer(value): Answer with a score of 1-5 based on only the constraint above is satisfied, where 5 is completely satisfied and 1 is not at all satisfied. Keep in mind these scores will be used to prioritize further planning.

Provide all of your responses as Thought, Action, <PAUSE> tuples using the following template:
Thought: (your reflection on the problem)
Action: (the action and action input you want to take)
<PAUSE>
"""

class Evaluator(object):
    in_context_examples = []
    def __init__(self, constraint, tools=None, **kwargs):
        self.tools = tools
        self.constraint = constraint
        self.setup_model()
        self.kwargs = kwargs
        self.answer = None

    def run_model_loop(self, start_msgs : List[Dict[str, str]], max_iter=20, verbose=False):
        self.messages = start_msgs
        self.tool_log = []
        if verbose:
            for msg in self.messages:
                print(msg)
        for iteration in range(max_iter):
            response = self.get_response(self.messages)+"\n"
            if verbose:
                print(response)
            self.messages.append({
                "role": "assistant",
                "content": response
            })
            name_pt = 'Action: (.*)\n'
            tool_names = re.findall(name_pt, response)
            if len(tool_names) <= 0:
                self.messages.append("Please follow the Thought, Action, <PAUSE> format with a valid tool name.")
                continue
            tool_name = tool_names[-1].strip().split("(")[0]
            tool_args = ")".join(
                "(".join(
                    tool_names[-1].strip().split("(")[1:]
                 ).split(")")[:-1]
            ).split(",")
            targs = [t.replace('"', "").replace("`", "").replace("'", "").strip() for t in tool_args]
            tool_args = targs
            if tool_name not in self.tools:
                self.messages.append({
                    "role": "user",
                    "content": f"Tool {tool_name} not found."
                })
                continue
            else:
                self.tool_log.append({
                    "tool": tool_name,
                    "args": tool_args
                })
                tool = self.tools[tool_name]
                try:
                    result = tool(self, *tool_args)
                    if result == "<<<END OF SESSION>>>":
                        break
                    self.messages.append({
                        "role": "user",
                        "content": result
                    })
                except Exception as e:
                    self.messages.append({
                        "role": "user",
                        "content": f"Error: {e}"
                    })
                    continue
        return self.answer, self.messages, self.tool_log

    def system_msg(self):
        """
        This function should return the system message.
        """
        return sysmsg.format(constraint=self.constraint)

    def __call__(self, rxn, max_iter=20, verbose=False) -> Tuple[int, List[Dict[str, str]], List[Dict[str, Any]]]:
        # Run the LLM agent loop with self.system_msg, and user prompt
        sysmsg = self.system_msg()
        start_msgs = []
        if len(sysmsg) > 0:
            start_msgs.append({"role": "system", "content": sysmsg})
        for user, asst in self.in_context_examples:
            start_msgs.append({"role": "user", "content": user})
            start_msgs.append({"role": "assistant", "content": asst})
        start_msgs.append({"role": "user", "content": rxn})
        if len(self.tools) > 0:
            assert len(sysmsg) > 0, "You have tools, but no system message."
        else:
            result = self.get_response(start_msgs)
            start_msgs.append({"role": "assistant", "content": result})
            self.messages = start_msgs
            self.tool_log = []
            return start_msgs, []
        return self.run_model_loop(start_msgs, max_iter=max_iter, verbose=verbose)
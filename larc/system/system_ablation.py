from ..extractors.base import Extractor
from ..evaluators.pipeline_ablation import Evaluator
from ..llms.claude import Claude
from ..utils.canonicalize import canonicalize
from hashlib import sha256
import json
import numpy as np
import os
import warnings

class ClaudeExtractor(Extractor, Claude):
    pass

class ClaudeEvaluator(Evaluator, Claude):
    pass

class System(object):
    def __init__(self, user_prompt : str, tools : dict, save_dir : str, impute_strategy = None, overall_weight: float = 0.5):
        self.user_prompt = user_prompt
        self.tools = tools
        self.extractor = ClaudeExtractor()
        self.constraints, self.weights, self.product = self.extractor(self.user_prompt)
        self.overall_weight = overall_weight / np.sum(self.weights) # normalize for the sum of constraint weights
        self.evaluators = [ClaudeEvaluator(c, tools=self.tools) for c in self.constraints]
        self.cache = [dict() for _ in range(len(self.evaluators))]
        self.last_hash = ""
        self.sums = np.zeros(len(self.evaluators))
        self.num_evaluated = 0
        self.eval_limit = 300
        self.save_dir = save_dir
        self.impute_strategy = impute_strategy
        if self.impute_strategy is None:
            self.impute_strategy = os.environ.get("IMPUTE_STRATEGY", None)
            if self.impute_strategy is None:
                warnings.warn("No imputation strategy provided. Defaulting to 'optimistic'.")
                self.impute_strategy = "optimistic"

    def do_eval_constraint(self, rxn : str, idx : int):
        if rxn in self.cache[idx]:
            return self.cache[idx][rxn]
        if self.num_evaluated >= self.eval_limit:
            print("DEBUGGING>>> Evaluation limit reached. Returning default score.")
            return self.default(idx)
            # print("DEBUGGING>>> Evaluation limit reached. Terminating.")
            # exit()
        reactants = [canonicalize(x) for x in rxn.split(">>")[0].strip().split(".")]
        products = [canonicalize(x) for x in rxn.split(">>")[1].strip().split(".")]
        if "Invalid SMILES." in reactants+products:
            print(f"Invalid SMILES detected. Skipping reaction: {rxn}")
            return self.default(idx)
        rxn = ".".join(sorted(reactants)) + ">>" + ".".join(sorted(products))
        if rxn in self.cache[idx]:
            return self.cache[idx][rxn]
        sha256_rxn = sha256(rxn.encode()).hexdigest()
        self.last_hash = sha256_rxn
        answer = -1
        messages = []
        tool_log = []
        reuse_results = str(os.environ.get("REUSE_RESULTS", "0"))
        if reuse_results in ["0", "False", "false", "no", "No", "NO"]:
            reuse_results = False
        else:
            reuse_results = True
        if os.path.exists(f"{self.save_dir}/rxn_{sha256_rxn}_{idx:03d}.json") and reuse_results:
            print("DEBUGGING>>> Reusing results for reaction", rxn)
            with open(f"{self.save_dir}/rxn_{sha256_rxn}_{idx:03d}.json", "r") as f:
                data = json.load(f)
            try:
                answer = float(data["log"][-1]["inputs"][-1])
            except:
                answer = -1
            answer = (answer - 1)/4
            if answer < 0:
                answer = self.default(idx)
            messages = data["messages"]
            tool_log = data["log"]
        else:
            answer, messages, tool_log = self.evaluators[idx](rxn)
            answer = (answer - 1)/4 # normalize to [0, 1]
            if answer < 0:
                answer = self.default(idx)
            with open(f"{self.save_dir}/rxn_{sha256_rxn}_{idx:03d}.json", "w") as f:
                json.dump({"reaction": rxn, "answer": answer, "messages": messages, "log": tool_log}, f)
        self.sums[idx] += answer
        if idx == 0: self.num_evaluated += 1
        self.cache[idx][rxn] = answer

    def do_eval(self, rxn):
        results = np.zeros(len(self.evaluators))
        for i in range(len(self.evaluators)):
            try:
                results[i] = self.do_eval_constraint(rxn, i)
            except Exception as e:
                lh = self.last_hash
                print(f"Error evaluating constraint {i} for reaction {rxn}. ({lh})", e)
                results[i] = -1
            if results[i] == -1:
                results[i] = float(self.default(i))
        return self[rxn]
    
    def default(self, idx=None):
        if idx is not None:
            if self.impute_strategy == "pessimistic" or self.impute_strategy == "min":
                return 0.0
            elif self.impute_strategy == "optimistic" or self.impute_strategy == "max":
                return 1.0
            elif self.impute_strategy == "mean" or self.impute_strategy == "average":
                return self.sums[idx] / self.num_evaluated
        else:
            if self.impute_strategy == "pessimistic" or self.impute_strategy == "min":
                return np.zeros(len(self.evaluators))
            elif self.impute_strategy == "optimistic" or self.impute_strategy == "max":
                return np.ones(len(self.evaluators))
            elif self.impute_strategy == "mean" or self.impute_strategy == "average":
                return self.sums / self.num_evaluated
    
    def __getitem__(self, rxn):
        results = np.zeros(len(self.evaluators))
        if rxn in self.cache[-1]:
            for i in range(len(self.evaluators)):
                results[i] = self.cache[i][rxn]
        else:
            reactants = [canonicalize(x) for x in rxn.split(">>")[0].strip().split(".")]
            products = [canonicalize(x) for x in rxn.split(">>")[1].strip().split(".")]
            rxn = ".".join(sorted(reactants)) + ">>" + ".".join(sorted(products))
            if rxn in self.cache[-1]:
                for i in range(len(self.evaluators)):
                    results[i] = self.cache[i][rxn]
            else:
                return self.default()
        return self.overall_weight*float(np.dot(self.weights, results))
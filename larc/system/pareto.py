from ..extractors.mistral import Extractor
from ..evaluators.pipeline_mistral import Evaluator
from ..llms.mistral import MistralNemo12B
from ..utils.canonicalize import canonicalize
from hashlib import sha256
import json
import numpy as np
import os
import warnings

class MistralExtractor(Extractor, MistralNemo12B):
    pass

class MistralEvaluator(Evaluator, MistralNemo12B):
    pass

class System(object):
    def __init__(self, user_prompt : str, tools : dict, save_dir : str, impute_strategy = None, overall_weight: float = 0.5):
        self.user_prompt = user_prompt
        self.tools = tools
        self.extractor = MistralExtractor()
        self.constraints, self.weights, self.product = self.extractor(self.user_prompt)
        self.constraints = ["No carcinogens.  Avoid all known or suspected carcinogens.", "Avoid pyrophoric or water-reactive substances."]
        del self.extractor
        self.evaluators = [MistralEvaluator(c, tools=self.tools) for c in self.constraints]
        self.cache = [dict() for _ in range(len(self.evaluators))]
        self.last_hash = ""
        self.sums = np.zeros(len(self.evaluators))
        self.num_evaluated = 0
        self.evaluation_limit = int(os.environ.get("EVALUATION_LIMIT", 0))
        self.save_dir = save_dir
        self.impute_strategy = impute_strategy
        if self.impute_strategy is None:
            self.impute_strategy = os.environ.get("IMPUTE_STRATEGY", None)
            if self.impute_strategy is None:
                warnings.warn("No imputation strategy provided. Defaulting to 'optimistic'.")
                self.impute_strategy = "optimistic"
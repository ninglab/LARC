from transformers import pipeline
import torch
from .base import LLM

class TransformersLLM(LLM):
    def setup_model(self):
        self.model = None
        self.sampling = None
        self.system_strategy = "combine" # alternative: "separate"
        self.torch_dtype = torch.float16
        self.pipeline = pipeline("text-generation", model=self.model, torch_dtype=self.torch_dtype)
    
    def get_response(self, messages, retry=True):
        # setup vllm model for retry
        system = None
        if messages[0]["role"] == "system":
            # handle system message
            if self.system_strategy.lower() == "combine":
                # combine system message with first user message
                messages = [{"role": "user", "content": messages[0]["content"] + " " + messages[1]["content"]}] + messages[2:]
            elif self.system_strategy.lower() == "separate":
                pass
        try:
            # get response from model and store in result
            result = self.pipeline(messages)[0]["generated_text"][-1]["content"]
            return result
        except Exception as e:
            # handle exceptions loudly for now
            raise e
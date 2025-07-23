import torch
from transformers import GenerationConfig
from .transformers import TransformersLLM, pipeline
from ..utils.run_once import run_once

@run_once
def init_llama():
    print("Initializing Llama pipeline...")
    _pipeline = pipeline("text-generation", model="meta-llama/Llama-3.1-8B-Instruct")
    genconf = _pipeline.generation_config.to_dict()
    genconf.update({"max_length": 2048})
    genconf.update({"max_new_tokens": 2048})
    _pipeline.generation_config = GenerationConfig.from_dict(genconf)
    return _pipeline

class Llama8B(TransformersLLM):
    def setup_model(self):
        self.model = "meta-llama/Llama-3.1-8B-Instruct"
        self.system_strategy = "combine" # alternative: "separate"
        self.torch_dtype = None # torch.float16
        self.pipeline = init_llama()


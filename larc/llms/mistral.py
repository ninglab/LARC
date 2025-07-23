import torch
from transformers import GenerationConfig, BitsAndBytesConfig
from .transformers import TransformersLLM, pipeline
from ..utils.run_once import run_once

@run_once
def init_mistral():
    print("Initializing Mistral pipeline...")
    # quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    # _pipeline = pipeline("text-generation", model="mistralai/Mistral-Nemo-Instruct-2407", torch_dtype="auto", model_kwargs={"quantization_config": quantization_config})
    _pipeline = pipeline("text-generation", model="mistralai/Mistral-Nemo-Instruct-2407", torch_dtype=torch.float16)
    genconf = _pipeline.generation_config.to_dict()
    genconf.update({"max_length": 2048})
    genconf.update({"max_new_tokens": 2048})
    _pipeline.generation_config = GenerationConfig.from_dict(genconf)
    return _pipeline

class MistralNemo12B(TransformersLLM):
    def setup_model(self):
        self.model = "mistralai/Mistral-Nemo-Instruct-2407"
        self.system_strategy = "combine" # alternative: "separate"
        self.pipeline = init_mistral()
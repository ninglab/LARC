import torch
from transformers import GenerationConfig
from .transformers import TransformersLLM, pipeline

_pipeline = pipeline("text-generation", model="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
genconf = _pipeline.generation_config.to_dict()
genconf.update({"max_length": 40000})
genconf.update({"max_new_tokens": 40000})
_pipeline.generation_config = GenerationConfig.from_dict(genconf)

class DeepSeekR1Qwen7B(TransformersLLM):
    def setup_model(self):
        self.model = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
        self.system_strategy = "combine" # alternative: "separate"
        self.torch_dtype = None # torch.float16
        self.pipeline = _pipeline
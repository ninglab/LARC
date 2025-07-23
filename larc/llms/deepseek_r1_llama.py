import torch
from transformers import GenerationConfig
from .transformers import TransformersLLM, pipeline

# class DeepSeekR1Llama70B(TransformersLLM):
#     def setup_model(self):
#         self.model = "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"
#         self.system_strategy = "combine" # alternative: "separate"
#         self.torch_dtype = None #torch.float16
#         self.pipeline = pipeline("text-generation", model=self.model, torch_dtype=self.torch_dtype)
#         genconf = self.pipeline.generation_config.to_dict()
#         genconf.update({"max_length": 1024})
#         genconf.update({"max_new_tokens": 1024})
#         self.pipeline.generation_config = GenerationConfig.from_dict(genconf)
        
# class DeepSeekR1Qwen1B(TransformersLLM):
#     def setup_model(self):
#         self.model = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
#         self.system_strategy = "combine" # alternative: "separate"
#         self.torch_dtype = None # torch.float16
#         self.pipeline = pipeline("text-generation", model=self.model, torch_dtype=self.torch_dtype)
#         genconf = self.pipeline.generation_config.to_dict()
#         genconf.update({"max_length": 1024})
#         genconf.update({"max_new_tokens": 1024})
#         self.pipeline.generation_config = GenerationConfig.from_dict(genconf)

# class DeepSeekR1Qwen7B(TransformersLLM):
#     def setup_model(self):
#         self.model = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
#         self.system_strategy = "combine" # alternative: "separate"
#         self.torch_dtype = None # torch.float16
#         self.pipeline = pipeline("text-generation", model=self.model, torch_dtype=self.torch_dtype)
#         genconf = self.pipeline.generation_config.to_dict()
#         genconf.update({"max_length": 1024})
#         genconf.update({"max_new_tokens": 1024})
#         self.pipeline.generation_config = GenerationConfig.from_dict(genconf)

_pipeline = pipeline("text-generation", model="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
genconf = _pipeline.generation_config.to_dict()
genconf.update({"max_length": 40000})
genconf.update({"max_new_tokens": 40000})
_pipeline.generation_config = GenerationConfig.from_dict(genconf)

class DeepSeekR1Llama8B(TransformersLLM):
    def setup_model(self):
        self.model = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
        self.system_strategy = "combine" # alternative: "separate"
        self.torch_dtype = None # torch.float16
        self.pipeline = _pipeline
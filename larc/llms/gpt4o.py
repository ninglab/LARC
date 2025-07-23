from openai import OpenAI
import time
from .base import LLM

class GPT4o(LLM):
    def setup_model(self):
        self.model = "gpt-4o-2024-08-06"
        self.base_url = None
        self.timestamp = 0
        self.api_key = None
    
    def get_response(self, messages, retry=True):
        client = OpenAI()
        if self.base_url:
            client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        # while self.timestamp > (time.time() - 30):
        #     time.sleep(10)
        self.timestamp = time.time()
        try:
            result = client.chat.completions.create(
                stop=["<PAUSE>"],
                messages=messages,
                model=self.model
            ).choices[0].message.content
            return result
        except Exception as e:
            if retry:
                time.sleep(0.5)
                return self.get_response(messages, retry=False)
            else:
                raise e
                
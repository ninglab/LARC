from .base import Tool
from ..evaluators.base import Evaluator

class Answer(Tool):
    def __call__(self, agent : Evaluator, *args):
        """Answer with a score of 1-5 based on only the constraint above is satisfied, where 5 is completely satisfied and 1 is not at all satisfied.
        Keep in mind these scores will be used to prioritize further planning."""
        agent.answer = int(args[0])
        return "<<<END OF SESSION>>>"
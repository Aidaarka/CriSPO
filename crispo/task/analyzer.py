# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import abc
from typing import Any, List, Sequence, Tuple, Union

from crispo.task.example import Example
from crispo.task.prompt import TaskPrompt


class AnalyzerPrompt(abc.ABC):
    """
    Builds and parses an analyzer prompt for metric conflict diagnosis.

    The analyzer receives top candidate prompts from the current step together
    with sample predictions, reference examples, and existing critiques. It
    returns a short global analysis string that can be injected into the next
    meta prompt generation attempt.
    """

    @abc.abstractmethod
    def fill(
        self,
        prompt_score_pairs: List[Tuple[TaskPrompt, Union[float, str, dict]]],
        predictions_per_prompt: List[Sequence[Union[str, Any]]],
        few_shot_examples: List[Example],
        critiques: List[str],
        metric_name: str,
    ) -> str:
        pass

    @abc.abstractmethod
    def parse(self, generation: str) -> str:
        pass

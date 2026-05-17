# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

from crispo.llms import LargeLanguageModel
from crispo.metrics.metric import Metric
from crispo.optimizer.meta_prompt import MetaPrompt
from crispo.task.analyzer import AnalyzerPrompt
from crispo.task.ast.analyzer_suffix import SuffixAnalyzerPrompt
from crispo.task.critique import CritiquePrompt
from crispo.task.example import Example
from crispo.task.prompt import TaskPrompt
from crispo.trainer.trainer import Trainer


@dataclass(eq=True, frozen=True)
class DummyTaskPrompt(TaskPrompt):
    def fill(self, x: Union[str, Any]) -> str:
        return f"{self.prompt}\n{x}"

    def parse(self, generation: str) -> Union[str, Any]:
        return generation


class ExactMatchMetric(Metric):
    def score(
        self, pred: Union[str, Any], gold: Union[str, Any], x: Union[str, Any] = None
    ) -> float:
        return 1.0 if str(pred).strip() == str(gold).strip() else 0.0


class DummyTaskLLM(LargeLanguageModel):
    def generate(self, prompt) -> str:
        return "gold"


class DummyMetaLLM(LargeLanguageModel):
    def generate(self, prompt) -> str:
        if isinstance(prompt, str) and prompt.startswith("ANALYZER_PROMPT"):
            return "<analysis>Prefer concise and faithful wording.</analysis>"
        if isinstance(prompt, str) and prompt.startswith("CRITIQUE_PROMPT"):
            return "<critique>Remove non-faithful details.</critique>"
        if isinstance(prompt, str) and prompt.startswith("META_PROMPT"):
            return "<instruction>prompt-2</instruction>"
        return ""


class DummyMetaPrompt(MetaPrompt):
    def __init__(self) -> None:
        self.last_analyzer_analysis = ""

    def fill(
        self,
        prompt_score_pairs: List[Tuple[TaskPrompt, float]],
        few_shot_examples: List[Example],
        **kwargs,
    ) -> str:
        self.last_analyzer_analysis = kwargs.get("analyzer_analysis", "")
        return f"META_PROMPT\n{self.last_analyzer_analysis}"

    def parse(self, generation: str) -> TaskPrompt:
        start = generation.find("<instruction>")
        end = generation.find("</instruction>")
        if start != -1 and end != -1:
            start += len("<instruction>")
            return DummyTaskPrompt(prompt=generation[start:end].strip())
        return DummyTaskPrompt(prompt="fallback-prompt")


class DummyCritiquePrompt(CritiquePrompt):
    def fill(
        self,
        prompt,
        predictions: List[Union[str, Any]],
        few_shot_examples: List[Example],
    ) -> str:
        return "CRITIQUE_PROMPT"

    def parse(self, generation: str):
        return generation


class DummyAnalyzerPrompt(AnalyzerPrompt):
    def fill(
        self,
        prompt_score_pairs: List[Tuple[TaskPrompt, Union[float, str, dict]]],
        predictions_per_prompt: List[Sequence[Union[str, Any]]],
        few_shot_examples: List[Example],
        critiques: List[str],
        metric_name: str,
    ) -> str:
        return "ANALYZER_PROMPT"

    def parse(self, generation: str) -> str:
        start = generation.find("<analysis>")
        end = generation.find("</analysis>")
        if start != -1 and end != -1:
            start += len("<analysis>")
            return generation[start:end].strip()
        return generation


def test_trainer_passes_analyzer_output_to_meta_prompt(tmp_path: Path):
    trainer = Trainer(str(tmp_path / "outputs"))
    train = [Example(x="x1", y="gold"), Example(x="x2", y="gold")]
    meta_prompt = DummyMetaPrompt()

    trainer.fit(
        train=train,
        dev=None,
        initial_task_prompts={DummyTaskPrompt(prompt="prompt-1")},
        meta_prompt=meta_prompt,
        meta_llm=DummyMetaLLM(),
        metric=ExactMatchMetric(),
        task_llm=DummyTaskLLM(),
        critique_prompt=DummyCritiquePrompt(),
        analyzer_prompt=DummyAnalyzerPrompt(),
        num_search_steps=1,
        num_new_prompts_in_each_step=1,
        num_few_shot_examples_in_meta_prompt=0,
        num_task_prompts_in_meta_prompt=1,
        analyzer_top_k=1,
        analyzer_num_examples=1,
    )

    assert meta_prompt.last_analyzer_analysis == "Prefer concise and faithful wording."


def test_suffix_analyzer_prompt_parse_prefers_analysis_tag():
    analyzer = SuffixAnalyzerPrompt()
    generation = "<analysis>Keep lexical overlap while avoiding hallucination.</analysis>"
    assert (
        analyzer.parse(generation)
        == "Keep lexical overlap while avoiding hallucination."
    )

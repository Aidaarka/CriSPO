# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from typing import Any, List, Sequence, Tuple, Union

from crispo.task.analyzer import AnalyzerPrompt
from crispo.task.example import Example
from crispo.task.prompt import TaskPrompt
from crispo.utilities.prompt_util import extract_xml_tag

_P = """
You are an analyzer for prompt suffix optimization in a multi-metric setting.

Below are top candidate postscripts with their scores, critiques, and sample predictions:
{candidate_summaries}

Below are representative input/reference examples:
{examples}

Primary evaluation metric: {metric_name}

Write a concise global analysis in <analysis> XML tags:
1. Identify metric conflicts and common failure patterns across candidates.
2. Point out what high-performing candidates do better than low-performing ones.
3. Give actionable guidance for the next postscript update.
""".strip()

_C = """
<candidate>
<postscript>{postscript}</postscript>
<score>{score}</score>
<critique>{critique}</critique>
<predictions>
{predictions}
</predictions>
</candidate>
""".strip()

_E = """
<example>
<input>
{document}
</input>
<reference>
{reference}
</reference>
</example>
""".strip()


class SuffixAnalyzerPrompt(AnalyzerPrompt):
    """
    Analyzer prompt specialized for AST suffix tuning.
    """

    def fill(
        self,
        prompt_score_pairs: List[Tuple[TaskPrompt, Union[float, str, dict]]],
        predictions_per_prompt: List[Sequence[Union[str, Any]]],
        few_shot_examples: List[Example],
        critiques: List[str],
        metric_name: str,
    ) -> str:
        candidate_summaries = []
        for (prompt, score), predictions, critique in zip(
            prompt_score_pairs, predictions_per_prompt, critiques
        ):
            score_text = score if isinstance(score, str) else str(score)
            joined_predictions = "\n".join(f"- {p}" for p in predictions)
            candidate_summaries.append(
                _C.format(
                    postscript=prompt,
                    score=score_text,
                    critique=critique,
                    predictions=joined_predictions,
                )
            )

        examples = "\n".join(
            _E.format(document=example.x, reference=example.y)
            for example in few_shot_examples
        )
        return _P.format(
            candidate_summaries="\n".join(candidate_summaries),
            examples=examples,
            metric_name=metric_name,
        )

    def parse(self, generation: str) -> str:
        found = extract_xml_tag(generation, "analysis")
        if found:
            return found
        return generation

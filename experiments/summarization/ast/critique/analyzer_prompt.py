# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from typing import Any, List, Sequence, Tuple, Union

from crispo.task.analyzer import AnalyzerPrompt
from crispo.task.example import Example
from crispo.task.prompt import TaskPrompt
from crispo.utilities.prompt_util import extract_xml_tag

_P = """
In a summarization task, a writer is given an input text to write a summary
following a fixed instruction and an optimized postscript.

Top candidate postscripts from the current step:
{candidate_summaries}

Representative examples:
{examples}

Primary metric(s): {metric_name}

Write a concise global analysis in <analysis> tags that:
1. Explains cross-metric trade-offs among candidates.
2. Highlights recurring failure patterns in predictions.
3. Recommends the next postscript update direction.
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
<reference_summary>
{summary}
</reference_summary>
</example>
""".strip()


class SummarizationSuffixAnalyzerPrompt(AnalyzerPrompt):
    """
    Summarization-specific analyzer prompt used by AST runs.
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
            candidate_summaries.append(
                _C.format(
                    postscript=prompt,
                    score=score_text,
                    critique=critique,
                    predictions="\n".join(f"- {prediction}" for prediction in predictions),
                )
            )

        examples = "\n".join(
            _E.format(document=example.x, summary=example.y)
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

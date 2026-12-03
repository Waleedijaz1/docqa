"""LLM-as-judge metrics.

* Faithfulness  - is every claim in the answer supported by the retrieved passages?
                  The judge splits the answer into atomic claims and labels each one.
                  score = supported claims / total claims.
* Correctness   - does the answer agree with the human-written reference answer?
                  correct = 1.0, partially correct = 0.5, incorrect = 0.0.

Both judges use structured outputs so the verdict is always machine-readable,
and both are asked for a short rationale *before* the verdict.
"""

from __future__ import annotations

from docqa.config import Settings
from docqa.llm import complete_json

FAITHFULNESS_SYSTEM = """You are a strict fact-checker evaluating a retrieval-augmented answer.
Break the ANSWER into atomic factual claims (ignore citation markers like [1] and ignore statements that only say information is missing).
For each claim decide whether it is fully supported by the PASSAGES alone. A claim with a number, limit or condition that differs from the passages is NOT supported. Do not use outside knowledge."""

FAITHFULNESS_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "reasoning": {"type": "string"},
                    "supported": {"type": "boolean"},
                },
                "required": ["claim", "reasoning", "supported"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}

CORRECTNESS_SYSTEM = """You grade answers to questions about company HR policies against a reference answer written by an expert.
- "correct": the candidate contains the key facts of the reference (numbers, limits, conditions) and nothing that contradicts it. Extra correct detail is fine.
- "partially_correct": the candidate gets the main point right but misses an important condition or number, or is only partly right.
- "incorrect": the candidate contradicts the reference, gives the wrong number, misses the main point, or wrongly says the information is unavailable."""

CORRECTNESS_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "verdict": {"type": "string", "enum": ["correct", "partially_correct", "incorrect"]},
    },
    "required": ["reasoning", "verdict"],
    "additionalProperties": False,
}

VERDICT_SCORE = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}


def judge_faithfulness(answer: str, passages: list[str], settings: Settings) -> dict:
    ctx = "\n\n".join(f"<passage id=\"{i}\">\n{p}\n</passage>" for i, p in enumerate(passages, 1))
    data, _ = complete_json(
        system=FAITHFULNESS_SYSTEM,
        user=f"<passages>\n{ctx}\n</passages>\n\n<answer>\n{answer}\n</answer>",
        schema=FAITHFULNESS_SCHEMA,
        model=settings.judge_model,
        effort=settings.judge_effort,
    )
    claims = data.get("claims", [])
    score = sum(c["supported"] for c in claims) / len(claims) if claims else 1.0
    return {"faithfulness": score, "claims": claims}


def judge_correctness(question: str, reference: str, answer: str, settings: Settings) -> dict:
    data, _ = complete_json(
        system=CORRECTNESS_SYSTEM,
        user=(
            f"<question>{question}</question>\n<reference_answer>{reference}</reference_answer>\n"
            f"<candidate_answer>{answer}</candidate_answer>"
        ),
        schema=CORRECTNESS_SCHEMA,
        model=settings.judge_model,
        effort=settings.judge_effort,
    )
    return {"correctness": VERDICT_SCORE[data["verdict"]], "verdict": data["verdict"], "reasoning": data["reasoning"]}

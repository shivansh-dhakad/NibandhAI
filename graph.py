from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from pydantic import BaseModel, Field
from preprocess import preprocess_node, ParagraphInfo, Metadata
import operator
import os

class EvidenceItem(BaseModel):
    sentence_id: str = Field(description="The tagged sentence this evidence points to, e.g. 'P5-S2'")
    quote: str = Field(description="A short (<20 word) quote or close paraphrase of the sentence that supports the claim")


class EvaluationSchema(BaseModel):
    scores: int = Field(description="Score out of 10 for this dimension only", ge=0, le=10)
    confidence: float = Field(description="Self-rated confidence in this score, 0.0 to 1.0", ge=0.0, le=1.0)
    reasoning: str = Field(description="1-2 sentence justification for the score, not a full essay review")
    strengths: list[str] = Field(description="Short bullet points — what the essay does well on this dimension only")
    weaknesses: list[str] = Field(description="Short bullet points — what the essay does poorly on this dimension only")
    suggestions: list[str] = Field(description="Short bullet points — concrete changes to improve this dimension to UPSC level")
    evidence: list[EvidenceItem] = Field(description="Sentence-level citations backing the strengths/weaknesses above", default_factory=list)


class EvaluationRecord(TypedDict):
    dimension: str
    dimension_name: str
    scores: int
    confidence: float
    reasoning: str
    strengths: list[str]
    weaknesses: list[str]
    suggestions: list[str]
    evidence: list[dict]


class JudgeIssue(BaseModel):
    dimension: str = Field(description="Which dimension(s) the issue relates to, e.g. 'coherence' or 'arguments, balance'")
    issue_type: str = Field(description="One of: contradiction, score_feedback_mismatch, unsupported_suggestion, missing_evidence")
    detail: str = Field(description="1-2 sentence explanation of the problem")


class JudgeVerdict(BaseModel):
    consistent: bool = Field(description="True if no material issues were found across the 15 evaluations")
    issues: list[JudgeIssue] = Field(description="List of problems found; empty if consistent is True", default_factory=list)
    notes: str = Field(description="Brief overall note on evaluation quality/consistency", default="")


class UPSC(TypedDict):
    topic: str
    essay: str
    # from preprocessing node
    word_count: int
    sentence_count: int
    paragraph_count: int
    paragraphs: list[ParagraphInfo]
    metadata: Metadata
    # from 15 evaluation nodes
    evaluations: Annotated[list[EvaluationRecord], operator.add]
    # downstream
    aggregation: dict
    judge_verdict: dict
    final_report: str


# rubrics
RUBRICS: dict = {
    "topic_evaluation": {
        "name": "Topic Understanding",
        "focus": "Has the writer correctly understood what the topic/quote is actually asking? Do they address its precise meaning rather than a generic adjacent theme?",
        "exclude": "Do not score how well-organized or how deep the essay is — only whether the topic itself was correctly understood.",
    },
    "scope": {
        "name": "Scope",
        "focus": "Does the essay stay within the boundaries the topic implies, without wandering into tangential territory or being too narrow?",
        "exclude": "Do not score relevance of individual examples or overall coverage breadth — only whether the essay's boundaries match the topic's boundaries.",
    },
    "relevance": {
        "name": "Relevance",
        "focus": "Is every paragraph/point actually in service of the topic, or does content drift into unrelated material?",
        "exclude": "Do not re-score scope (boundary-setting) — score whether content *within* those boundaries is on-point.",
    },
    "introduction": {
        "name": "Introduction Quality",
        "focus": "Does the opening paragraph frame the topic effectively and signal the essay's direction/thesis?",
        "exclude": "Only evaluate paragraph P1 (or the opening 1-2 paragraphs). Do not evaluate the rest of the essay.",
    },
    "logical_organization": {
        "name": "Logical Organization",
        "focus": "Does the essay follow a sensible structural sequence (e.g. definition -> dimensions -> examples -> counter-view -> conclusion)? Is there a discernible plan?",
        "exclude": "Do not score sentence-to-sentence flow (that's Coherence) — score paragraph-level structure and sequencing.",
    },
    "coherence": {
        "name": "Coherence",
        "focus": "Do ideas flow logically from sentence to sentence and paragraph to paragraph, with clear transitions and no abrupt jumps?",
        "exclude": "Do not score the overall structural plan (that's Logical Organization) — score local flow and transitions.",
    },
    "analytical_depth": {
        "name": "Analytical Depth",
        "focus": "Does the essay go beyond description into genuine analysis — causes, implications, trade-offs, second-order effects?",
        "exclude": "Do not score breadth of topics covered (that's Multi-dimensional Coverage) — score depth of reasoning on the points it does make.",
    },
    "multidimensional_coverage": {
        "name": "Multi-dimensional Coverage",
        "focus": "Does the essay address the topic from multiple angles (e.g. social, economic, political, ethical, technological) rather than just one lens?",
        "exclude": "Do not score how deeply any single dimension is analyzed — only how many relevant dimensions are touched.",
    },
    "examples": {
        "name": "Examples",
        "focus": "Are examples specific, accurate, and well-integrated (not generic or forced)?",
        "exclude": "Do not score the underlying argument's logic — only the quality/specificity of supporting examples.",
    },
    "arguments": {
        "name": "Arguments",
        "focus": "Are claims backed by reasoning rather than assertion? Is the logic internally valid?",
        "exclude": "Do not score whether both sides are presented (that's Balance) — score the soundness of the reasoning given.",
    },
    "balance": {
        "name": "Balance",
        "focus": "Does the essay present multiple viewpoints/counter-arguments fairly rather than being one-sided?",
        "exclude": "Do not score reasoning quality (that's Arguments) — score whether opposing perspectives are represented.",
    },
    "originality": {
        "name": "Originality",
        "focus": "Does the essay show independent thought, fresh framing, or novel connections, rather than reciting boilerplate points?",
        "exclude": "Do not score factual correctness or structure — only distinctiveness of thought.",
    },
    "language": {
        "name": "Language & Expression",
        "focus": "Is the language grammatically correct, precise, and appropriately formal for the exam context?",
        "exclude": "Do not score argument quality or structure — only grammar, vocabulary, and sentence construction.",
    },
    "conclusion": {
        "name": "Conclusion Quality",
        "focus": "Does the closing paragraph synthesize the essay's argument and end on a constructive/forward-looking note, rather than just repeating the introduction?",
        "exclude": "Only evaluate the closing paragraph(s). Do not re-evaluate the body.",
    },
    "overall_consistency": {
        "name": "Overall Consistency",
        "focus": "Does the essay maintain a consistent stance/thesis from introduction to conclusion without self-contradiction?",
        "exclude": "Do not score structure or language quality — only whether the essay's own position stays internally consistent.",
    },
}


def _format_paragraphs(paragraphs: list) -> str:
    blocks = []
    for p in paragraphs:
        tagged_sentences = " ".join(
            f"[{p['id']}-S{i}] {s}" for i, s in enumerate(p["sentences"], start=1)
        )
        blocks.append(tagged_sentences)
    return "\n\n".join(blocks)


def _build_prompt(rubric_key: str, state: UPSC) -> str:
    rubric = RUBRICS[rubric_key]
    return f"""You are evaluating one specific dimension of a UPSC essay.

        DIMENSION: {rubric['name']}
        WHAT TO SCORE: {rubric['focus']}
        WHAT NOT TO SCORE: {rubric['exclude']}

        TOPIC: {state['topic']}

        ESSAY (every sentence is tagged with an ID like [P5-S2] — a paragraph, then sentence, number):
        {_format_paragraphs(state['paragraphs'])}

        When you cite evidence, use the exact sentence_id tags shown above (e.g. "P5-S2"), not paragraph IDs alone.
        Keep reasoning, strengths, weaknesses, and suggestions terse and non-repetitive — short bullet points, not prose paragraphs."""


def make_evaluation_node(rubric_key: str, structured_llm):
    def node(state: UPSC) -> dict:
        prompt = _build_prompt(rubric_key, state)
        result: EvaluationSchema = structured_llm.invoke(prompt)

        record: EvaluationRecord = {
            "dimension": rubric_key,
            "dimension_name": RUBRICS[rubric_key]["name"],
            "scores": result.scores,
            "confidence": result.confidence,
            "reasoning": result.reasoning,
            "strengths": result.strengths,
            "weaknesses": result.weaknesses,
            "suggestions": result.suggestions,
            "evidence": [e.model_dump() for e in result.evidence],
        }
        return {"evaluations": [record]}

    node.__name__ = f"evaluate_{rubric_key}"
    return node


# aggregation — deterministic, no LLM call
LOW_SCORE_THRESHOLD = 5
LOW_CONFIDENCE_THRESHOLD = 0.5


def aggregate(state: UPSC) -> dict:
    evaluations = state["evaluations"]

    dimension_scores = {e["dimension"]: e["scores"] for e in evaluations}
    dimension_confidence = {e["dimension"]: e["confidence"] for e in evaluations}
    weighted_score = sum(dimension_scores.values()) / len(dimension_scores)
    avg_confidence = sum(dimension_confidence.values()) / len(dimension_confidence)

    flagged_low = [e["dimension"] for e in evaluations if e["scores"] < LOW_SCORE_THRESHOLD]
    flagged_low_confidence = [
        e["dimension"] for e in evaluations if e["confidence"] < LOW_CONFIDENCE_THRESHOLD
    ]

    return {
        "aggregation": {
            "weighted_score": round(weighted_score, 2),
            "avg_confidence": round(avg_confidence, 2),
            "dimension_scores": dimension_scores,
            "dimension_confidence": dimension_confidence,
            "flagged_low": flagged_low,
            "flagged_low_confidence": flagged_low_confidence,
        }
    }


def _format_evaluations_for_judge(evaluations: list) -> str:
    return "\n\n".join(
        f"[{e['dimension']}] score={e['scores']}/10 confidence={e['confidence']}\n"
        f"reasoning: {e['reasoning']}\n"
        f"strengths: {e['strengths']}\n"
        f"weaknesses: {e['weaknesses']}\n"
        f"suggestions: {e['suggestions']}\n"
        f"evidence: {e['evidence']}"
        for e in evaluations
    )


def make_judge_node(judge_llm):
    def judge(state: UPSC) -> dict:
        prompt = f"""You are a quality-control judge reviewing 15 independent dimension evaluations of a UPSC essay,
            each written by a separate evaluator that only saw its own dimension.

            Check across ALL evaluations below for:
            - Contradictions between dimensions (e.g. one says the structure is disorganized, another praises the same passage's organization)
            - A score that doesn't match its written reasoning (e.g. score=9 but reasoning describes serious flaws)
            - Suggestions that don't correspond to any listed weakness
            - Strengths/weaknesses claims with no evidence entry backing them

            EVALUATIONS:
            {_format_evaluations_for_judge(state['evaluations'])}"""

        result: JudgeVerdict = judge_llm.invoke(prompt)
        return {"judge_verdict": result.model_dump()}

    return judge


def make_final_report_node(llm):
    def final_report(state: UPSC) -> dict:
        aggregation = state["aggregation"]
        verdict = state["judge_verdict"]

        prompt = f"""Write a polished UPSC essay evaluation report for a student, based on the structured data below.
            Do not re-derive scores — use the numbers given. Synthesize across dimensions instead of listing each one separately;
            group related dimensions together, and only mention the judge's flagged issues if consistent is False.

            TOPIC: {state['topic']}

            OVERALL: weighted_score={aggregation['weighted_score']}/10, avg_confidence={aggregation['avg_confidence']}
            LOW-SCORING DIMENSIONS: {aggregation['flagged_low']}
            LOW-CONFIDENCE DIMENSIONS: {aggregation['flagged_low_confidence']}

            PER-DIMENSION EVALUATIONS:
            {_format_evaluations_for_judge(state['evaluations'])}

            JUDGE VERDICT: {verdict}

            Write in a constructive, exam-coach tone. Structure: brief overall assessment, key strengths (2-3),
            key weaknesses (2-3), concrete next steps to reach UPSC level. Keep it under 400 words."""

        result = llm.invoke(prompt)
        return {"final_report": result.content}

    return final_report


def build_graph(llm):
    """Construct and compile the full evaluation graph against a given ChatOllama instance."""
    structured_llm = llm.with_structured_output(EvaluationSchema)
    judge_llm = llm.with_structured_output(JudgeVerdict)

    graph = StateGraph(UPSC)
    graph.add_node("preprocess", preprocess_node)
    for key in RUBRICS:
        graph.add_node(key, make_evaluation_node(key, structured_llm))
    graph.add_node("aggregate", aggregate)
    graph.add_node("judge", make_judge_node(judge_llm))
    graph.add_node("final_report", make_final_report_node(llm))

    graph.add_edge(START, "preprocess")
    for key in RUBRICS:
        graph.add_edge("preprocess", key)
    for key in RUBRICS:
        graph.add_edge(key, "aggregate")
    graph.add_edge("aggregate", "judge")
    graph.add_edge("judge", "final_report")
    graph.add_edge("final_report", END)
    compiled = graph.compile()

    try:
        mermaid = compiled.get_graph().draw_mermaid()
        with open(os.path.join(os.path.dirname(__file__), "graph.mmd"), "w", encoding="utf-8") as f:
            f.write(mermaid)
    except Exception:
        pass

    return compiled
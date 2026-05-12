from __future__ import annotations

from dataclasses import dataclass

import jiwer
from rapidfuzz import fuzz

from .normalization import locality_variants, normalize_text


@dataclass(frozen=True)
class MetricResult:
    wer: float
    cer: float
    entity_hit: bool
    entity_score: float


def entity_scores(hypothesis: str, localities: tuple[str, ...]) -> list[float]:
    normalized_hypothesis = normalize_text(hypothesis)
    if not localities:
        return []

    scores = []
    for locality in localities:
        variant_scores = [
            fuzz.partial_ratio(variant, normalized_hypothesis)
            for variant in locality_variants(locality)
        ]
        scores.append(max(variant_scores) if variant_scores else 0.0)
    return scores


def compute_metrics(
    ground_truth: str,
    hypothesis: str,
    localities: tuple[str, ...],
    entity_threshold: int = 85,
) -> MetricResult:
    normalized_truth = normalize_text(ground_truth)
    normalized_hypothesis = normalize_text(hypothesis)

    if not normalized_truth and not normalized_hypothesis:
        wer = 0.0
        cer = 0.0
    elif not normalized_truth:
        wer = 1.0
        cer = 1.0
    else:
        wer = jiwer.wer(normalized_truth, normalized_hypothesis)
        cer = jiwer.cer(normalized_truth, normalized_hypothesis)

    scores = entity_scores(hypothesis, localities)
    entity_score = float(min(scores)) if scores else 0.0
    return MetricResult(
        wer=wer,
        cer=cer,
        entity_hit=bool(scores) and all(score >= entity_threshold for score in scores),
        entity_score=entity_score,
    )

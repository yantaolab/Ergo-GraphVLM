"""Score native reports with the paper estimator's frozen alignment model."""
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from statistics import mean

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from metric import Aligner, SECTIONS, extract_sections

DATA = Path(__file__).resolve().parents[1]/'entropy_data'
REPORT_SAMPLE_COUNT = 2
TOPIC_THRESHOLD = .60
STATE_THRESHOLD = .75
REPORT_KEYS = ('Risk_Assessment', 'Rule_based_Evidence_Chain',
               'Risk_Source_Interpretation', 'Corrective_Recommendations')


@lru_cache(maxsize=1)
def frozen_vectorizers():
    frozen = json.loads((DATA/'tfidf_model.json').read_text())
    model = {}
    for section, spec in frozen.items():
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), token_pattern=r'(?u)\b\w+\b',
            lowercase=False, vocabulary=spec['vocabulary'],
        )
        vectorizer.idf_ = np.array(spec['idf'])
        model[section] = vectorizer
    return model


class FrozenAligner(Aligner):
    def __init__(self, units, vectorizer):
        texts = sorted({unit[key] for unit in units for key in ('topic_text', 'state_text')})
        self.matrix = vectorizer.transform(texts)
        self.index = {text: i for i, text in enumerate(texts)}


def parse_report(raw):
    text = re.sub(r'\s*```\s*$', '', re.sub(r'^\s*```(?:json)?\s*', '', raw, flags=re.I))
    def reject_constant(value):
        raise ValueError(f'Non-finite JSON value: {value}')

    obj = json.loads(text, parse_constant=reject_constant)
    if not isinstance(obj, dict) or obj.keys() != set(REPORT_KEYS):
        raise ValueError('Expected all four report sections.')
    if not all(isinstance(obj[key], dict) for key in REPORT_KEYS[:3]) or not isinstance(obj[REPORT_KEYS[-1]], list):
        raise ValueError('Expected three section objects and one recommendation array.')
    return obj


def measure(reports):
    if len(reports) != REPORT_SAMPLE_COUNT:
        raise ValueError(f'Exactly {REPORT_SAMPLE_COUNT} reports are required.')
    sections = dict.fromkeys(SECTIONS)
    topics = {section: [] for section in SECTIONS}
    if any(report is None for report in reports):
        return dict(sections=sections, overall=None, topics=topics)
    parsed = [extract_sections(report) for report in reports]
    vectorizers = frozen_vectorizers()
    for section in SECTIONS:
        samples = [units[section] for units, _ in parsed]
        if all(valid[section] for _, valid in parsed) and any(samples):
            units = [unit for sample in samples for unit in sample]
            aligner = FrozenAligner(units, vectorizers[section])
            sections[section], topics[section] = aligner.compare(samples, TOPIC_THRESHOLD, STATE_THRESHOLD)
    overall = mean(sections.values()) if all(value is not None for value in sections.values()) else None
    return dict(sections=sections, overall=overall, topics=topics)


def valid_reba_score(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value == int(value) and 1 <= value <= 15 else None


def supported_reba(report):
    if report is None:
        return None
    result = report['Risk_Assessment'].get('risk_scores', {})
    reba = result.get('REBA') if isinstance(result, dict) else None
    value = reba.get('final_score') if isinstance(reba, dict) else None
    return valid_reba_score(value)


def review_reasons(reports, entropy, baseline_reba):
    scores = [supported_reba(report) for report in reports]
    reasons = []
    if any(report is None for report in reports):
        reasons.append(f'A complete set of {REPORT_SAMPLE_COUNT} structured reports is unavailable.')
    if any(score is None for score in scores):
        reasons.append('At least one report lacks a determined REBA score. Check the required evidence.')
    elif len(set(scores)) > 1:
        reasons.append('The reports disagree on the final REBA score.')
    elif baseline_reba is not None and scores[0] != baseline_reba:
        reasons.append('The reports disagree with the baseline REBA score.')
    if baseline_reba is None:
        reasons.append('The baseline REBA score is unavailable. Check the required evidence.')
    if entropy is None and not reasons:
        reasons.append('At least one section could not be scored for entity entropy.')
    return reasons

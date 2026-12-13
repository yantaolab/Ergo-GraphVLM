"""Generate structured reports and compute the selected language entropy."""
from functools import lru_cache
import json
import logging
from pathlib import Path
from statistics import mean
from time import perf_counter
from PIL import Image
import torch
from transformers import GenerationConfig

from predictive_entropy_content import token_content_masks
from predictive_math import entropy_from_logits
from report_entropy import REPORT_SAMPLE_COUNT, measure, parse_report, review_reasons, supported_reba, valid_reba_score

MAX_NEW_TOKENS = 2000
TEMPERATURE = .8
TOP_P, TOP_K = .9, 50
LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def prompt():
    return Path(__file__).with_name('report_prompt.txt').read_text()


def build_context(evaluator, baseline):
    rules = evaluator.retrieve_intervention_rules_from_kg(
        features=baseline['_posture_features'], results=baseline, max_rules=6,
    )
    return {**baseline, 'InterventionRules': rules}


def token_entropy(tokenizer, ids, logits):
    masks, _ = token_content_masks(tokenizer, ids)
    if len(logits) != len(masks):
        raise ValueError('Generation logits and tokens do not align.')
    selected = [row for row, mask in zip(logits, masks) if mask['content']]
    values = []
    for i in range(0, len(selected), 32):
        block = torch.stack(selected[i:i+32], dim=1)
        entropies, _ = entropy_from_logits(block, torch)
        values.extend(entropies)
    return mean(values) if values else None


def assess(model, processor, image_path, payload, *, fast_mode=False):
    messages = [
        {'role': 'system', 'content': prompt()},
        {'role': 'user', 'content': [
            {'type': 'image', 'image': str(image_path)},
            {'type': 'text', 'text': json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)},
        ]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    with Image.open(image_path) as image:
        inputs = processor(text=[text], images=[image.convert('RGB')], return_tensors='pt', padding=True)
    inputs = inputs.to(next(model.parameters()).device)
    tokenizer = processor.tokenizer
    sample_count = 1 if fast_mode else REPORT_SAMPLE_COUNT
    generation = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMPERATURE,
        top_p=TOP_P, top_k=TOP_K, use_cache=True, repetition_penalty=1.,
        num_return_sequences=sample_count,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        return_dict_in_generate=fast_mode, output_logits=fast_mode,
    )
    reports = []
    raw_reports = []
    predictive = None
    with torch.inference_mode():
        print(f'VLM generating {sample_count} report(s), prompt tokens={inputs.input_ids.shape[1]}', flush=True)
        started_at = perf_counter()
        output = model.generate(**inputs, generation_config=generation)
        sequences = output.sequences if fast_mode else output
        generated = sequences[:, inputs.input_ids.shape[1]:].tolist()
        generation_seconds = perf_counter() - started_at
        token_counts = []
        for ids in generated:
            if tokenizer.eos_token_id in ids:
                ids = ids[:ids.index(tokenizer.eos_token_id) + 1]
            token_counts.append(len(ids))
            raw = processor.decode(ids, skip_special_tokens=True).strip()
            raw_reports.append(raw)
            try:
                report = parse_report(raw)
            except ValueError as exc:
                LOGGER.warning('Report %s could not be parsed: %s', len(raw_reports), exc)
                report = None
            reports.append(report)
            if fast_mode and report is not None:
                try:
                    predictive = token_entropy(tokenizer, ids, output.logits[:len(ids)])
                except (AssertionError, ValueError, KeyError, UnicodeError, RuntimeError):
                    LOGGER.exception('Token-entropy scoring failed')
        del output
    valid_count = sum(report is not None for report in reports)
    print(f'VLM generation completed in {generation_seconds:.2f}s, tokens={token_counts}, '
          f'valid reports={valid_count}/{sample_count}', flush=True)

    display_report = next((report for report in reports if report is not None), None)
    if fast_mode:
        reasons = []
        if display_report is None:
            reasons.append('The generated report could not be parsed.')
        elif supported_reba(display_report) is None:
            reasons.append('The report lacks a determined REBA score. Check the required evidence.')
        return dict(report=display_report, raw_reports=raw_reports, entropy=predictive, sections=None,
                    review_reasons=reasons)

    try:
        entity = measure(reports)
    except (TypeError, ValueError, RuntimeError):
        LOGGER.exception('Entity-entropy scoring failed')
        entity = {'overall': None, 'sections': None}
    baseline_reba = valid_reba_score(payload.get('REBA', {}).get('final_score'))
    reasons = review_reasons(reports, entity['overall'], baseline_reba)
    return dict(report=display_report, raw_reports=raw_reports, entropy=entity['overall'], sections=entity['sections'],
                review_reasons=reasons)

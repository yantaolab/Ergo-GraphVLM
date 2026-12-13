"""Sentence-topic state entropy with auditable lexical alignment.

This is a corrected exploratory estimator, not an entailment model or a gold
semantic metric. No threshold is selected by model ranking or dispersion.
"""
import json
import math
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer

SECTIONS=['risk_summary','scoring_logic','risk_source_interpretation','improvements']
NUM=r'[-+]?\d+(?:\.\d+)?'
BODY=r'upper[ _-]arm|lower[ _-]arm|neck|trunk|wrist|legs?'
VOCAB=json.loads((Path(__file__).parent/'vocabulary.json').read_text())
SYNONYMS=[
    (r'\b(?:elevate|elevated|elevating|raising|raised)\b','raise'),
    (r'\b(?:supplies|supply)\b','material'),(r'\bmaterials\b','material'),
    (r'\b(?:torso)\b','trunk'),(r'\bforearms?\b','lower arm'),
    (r'\bcervical\b','neck'),(r'\blumbar(?: spine)?\b','lower back'),
    (r'\b(?:reducing|reduced|reduction|decrease|decreasing|minimize|minimizing)\b','reduce'),
    (r'\b(?:bent|bending|flexed|flexion|stooping)\b','bend'),
    (r'\bmoderate\b','medium'),(r'\b(?:unavailable|undetermined|unverified|unclear)\b','unknown'),
    (r'\b(?:suggests|suggesting)\b','suggest'),(r'\b(?:raises|elevates)\b','raise'),
    (r'\b(?:reaching|overreaching)\b','reach'),(r'\b(?:repetitive|repeated)\b','repetition'),
    (r'\b(?:twisted|twisting)\b','twist'),(r'\bdegrees?\b|°',' angleunit '),
    (r'\b(?:worker|workers|the|a|an|is|are|was|were|to|of|and|with|at|for)\b',' '),
]
QUAL=r'\b(?:may|might|could|potential\w*|possible|possibly|likely|suggest\w*)\b'
UNKNOWN=r'\b(?:unknown|unclear|uncertain|undetermined|unavailable|unverified|missing|insufficient|occluded|obscured|cannot|unable)\b|\bnot\s+(?:visible|verified|established|provided|measurable|supplied)\b'
NEG=r'\b(?:not|never|no|without|absent)\b'


def stable(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'))


def normalize(text):
    text=str(text).lower().replace('_',' ')
    for pattern,replacement in SYNONYMS:text=re.sub(pattern,replacement,text)
    return ' '.join(re.findall(r'[a-z]+|[-+]?\d+(?:\.\d+)?',text))


def split_sentences(text):
    # Decimal points are not delimiters; short labels/scores remain valid units.
    if not isinstance(text,str):raise TypeError('Sentence splitting requires a scalar text, not JSON serialization.')
    pattern=r';\s*|(?<=[.!?])(?:\s+|$)|\n+|,\s*(?=(?:'+BODY+r')\b\s*'+NUM+r')'
    return [s.strip() for s in re.split(pattern,text,flags=re.I) if s.strip()]


def state_entropy(states):
    sample_count = len(states)
    counts = Counter(stable(state) for state in states)
    probabilities = [count / sample_count for count in counts.values()]
    return max(0.0, -sum(probability * math.log(probability) for probability in probabilities))


def canonical_number(s):return str(Decimal(str(s)).normalize())


def state_guard(text):
    # These are conservative whole-clause guards, not perfect local NLI scope.
    t=text.lower().replace('_',' ')
    modality='unknown' if re.search(UNKNOWN,t) else 'negative' if re.search(NEG,t) else 'conditional' if re.search(r'\bif\b|\bwhen\b',t) else 'qualified' if re.search(QUAL,t) else 'asserted'
    numbers=tuple(canonical_number(m.group()) for m in re.finditer(NUM,t))
    levels=tuple(re.findall(r'\b(?:very high|very low|high|medium|moderate|low|acceptable|unacceptable)\b',t))
    levels=tuple('medium' if v=='moderate' else v for v in levels)
    condition=re.search(r'\b(?:if|when)\b(.*)',t)
    return stable([modality,numbers,levels,normalize(condition[1]) if condition else None])


def topic_text(text):
    t=normalize(text)
    t=re.sub(NUM,' quantity ',t)
    t=re.sub(r'\b(?:not|never|no|without|unknown|missing|insufficient|cannot|unable|may|might|could|potential|possible|likely|suggest|high|medium|low|acceptable|unacceptable|if|when)\b',' ',t)
    return ' '.join(t.split()) or 'empty lexical topic'


def subject_guard(text):
    t=text.replace('_',' ')
    standard=tuple(sorted(set(re.findall(r'\b(?:REBA|RULA|OWAS|NIOSH)\b',t,re.I))))
    regions=tuple(sorted(k for k,p in VOCAB['BODY'].items() if re.search(p,t,re.I)))
    return stable([standard,regions])


def score_claims(text,standard):
    """Recognize both 'neck score2' and 'Neck47.95° (score2)' exactly."""
    results=[]
    # Preserve actual numbers as states, excluding numeric outcomes from identity.
    pattern=rf'\b({BODY})\b\s*(?:angle\s*)?(?:({NUM})\s*(?:°|degrees?)\s*)?(?:[→=:,-]\s*)?(?:\(?\s*(?:neck|trunk|upper[ -]arm|lower[ -]arm|wrist|leg)?\s*(?:base\s+)?score\s*(?:is|of|=|:)?\s*)({NUM})'
    for m in re.finditer(pattern,text,re.I):
        region=m[1].lower().replace('-',' ').replace('_',' ')
        if region=='legs':region='leg'
        results.append((['component_score',standard,region],{'score':canonical_number(m[3])},m.group()))
    return results


def extract_sections(obj):
    """Read native schema, never manufacture a risk-source Proxy."""
    output={s:[] for s in SECTIONS}
    valid={s:True for s in SECTIONS}

    def add(section,text,role,anchor=None,exact_state=None):
        if text is None or not str(text).strip():return
        text=str(text)
        output[section].append(dict(text=text,role=role,anchor=anchor,
            exact_state=exact_state,topic_text=topic_text(text),state_text=normalize(text),
            state_guard=state_guard(text),subject_guard=subject_guard(text)))

    def prose(section,value,role,standard=None):
        if value is None:return
        if not isinstance(value,str):
            valid[section]=False;return
        for text in split_sentences(value):
            claims=score_claims(text,standard or 'unspecified') if section=='scoring_logic' else []
            residual=text
            for anchor,state,span in claims:
                add(section,span,'explicit_component_score',stable(anchor),stable(state))
                residual=residual.replace(span,'',1)
            # Typed score relations are counted once, not also as format-dependent
            # prose. Keep any remaining claim rather than dropping the sentence.
            if re.search(r'[a-zA-Z0-9]',residual):add(section,residual,role)

    a=obj.get('Risk_Assessment')
    if not isinstance(a,dict) or not isinstance(a.get('overall_evaluation'),str):valid['risk_summary']=False
    else:
        prose('risk_summary',a['overall_evaluation'],'overall_evaluation')
        scores=a.get('risk_scores')
        if not isinstance(scores,dict):valid['scoring_logic']=False
        else:
            for standard,record in sorted(scores.items()):
                if not isinstance(record,dict):valid['scoring_logic']=False;continue
                for key in ['final_score','risk_level']:
                    if key not in record:valid['scoring_logic']=False;continue
                    value=record[key]
                    value='explicit_unknown' if value is None or str(value).lower() in ['unknown','unavailable','undetermined'] else value
                    add('scoring_logic',f'{standard} {key}: {value}','assessment_value',stable([standard,key]),stable(value))
                prose('scoring_logic',record.get('reason'),f'assessment_reason:{standard}',standard)
    b=obj.get('Rule_based_Evidence_Chain')
    if not isinstance(b,dict):valid['scoring_logic']=False
    else:
        features=b.get('posture_features');rules=b.get('triggered_rules');contrib=b.get('score_contributions')
        if not isinstance(features,list) or not isinstance(rules,list) or not isinstance(contrib,dict):valid['scoring_logic']=False
        else:
            for row in features:
                if not isinstance(row,dict) or 'region' not in row:valid['scoring_logic']=False;continue
                region=normalize(row['region'])
                prose('scoring_logic',row.get('observation'),f'posture_observation:{region}')
                for key in ['supplied_angle_deg','evidence_status']:
                    if key not in row:valid['scoring_logic']=False;continue
                    state=row[key] if row[key] is not None else 'explicit_unknown'
                    add('scoring_logic',f'{region} {key}: {state}',key,stable([key,region]),stable(state))
            for rule in rules:prose('scoring_logic',str(rule),'triggered_rule')
            for standard,record in sorted(contrib.items()):
                if not isinstance(record,dict):valid['scoring_logic']=False;continue
                for key,value in sorted(record.items()):prose('scoring_logic',value,f'contribution:{standard}:{key}',standard)
    c=obj.get('Risk_Source_Interpretation')
    if not isinstance(c,dict):valid['risk_source_interpretation']=False
    else:
        for key in ['main_risk_factors','affected_body_regions','evidence_limitations']:
            items=c.get(key)
            if not isinstance(items,list):valid['risk_source_interpretation']=False;continue
            for value in items:prose('risk_source_interpretation',str(value).replace('_',' '),key)
        prose('risk_source_interpretation',c.get('explanations'),'explanations')
    d=obj.get('Corrective_Recommendations')
    if not isinstance(d,list):valid['improvements']=False
    else:
        for row in d:
            if not isinstance(row,dict):valid['improvements']=False;continue
            for key in ['risk','evidence']:prose('improvements',row.get(key),key)
            for role in ['engineering_control','administrative_control']:
                value=row.get(role)
                if value is None:continue
                if not isinstance(value,str):valid['improvements']=False;continue
                for text in split_sentences(value):
                    goals={k for k,p in VOCAB['GOALS'].items() if re.search(p,text.replace('_',' '),re.I)}
                    if goals & {'raise_work_height','lower_work_height'}:
                        goals.discard('reduce_bending')
                        if not re.search(r'\b(?:also|additionally)\b.{0,30}\b(?:mechanical|hoist|cart)',text,re.I):goals.discard('mechanical_assistance')
                    if goals & {'rotation','breaks','planning'}:goals.discard('reduce_repetition')
                    if goals:
                        for goal in sorted(goals):
                            # Core-goal state ignores interchangeable equipment;
                            # polarity, conditional wording, and numbers remain.
                            add('improvements',text,role,stable(['control',role,goal]),state_guard(text))
                    else:add('improvements',text,role)
    # Within-report duplicates are not independent observations; preserve all
    # original unit spans separately in extraction output, dedup at state stage.
    return output,valid


class Aligner:
    def __init__(self,units):
        texts=sorted({u[k] for u in units for k in ['topic_text','state_text'] if u[k]})
        self.vectorizer=TfidfVectorizer(ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b',lowercase=False)
        self.matrix=self.vectorizer.fit_transform(texts)
        self.index={t:i for i,t in enumerate(texts)}

    def similarities(self,units,field):
        x=self.matrix[[self.index[u[field]] for u in units]]
        return (x@x.T).toarray()

    @staticmethod
    def labels(similarity,threshold):
        if len(similarity)==1:return np.array([0])
        distance=np.clip(1-similarity,0,1);np.fill_diagonal(distance,0)
        z=linkage(squareform(distance,checks=False),method='complete')
        return fcluster(z,t=1-threshold,criterion='distance')-1

    def topic_labels(self,units,threshold):
        sim=self.similarities(units,'topic_text')
        for i,a in enumerate(units):
            for j in range(i):
                b=units[j]
                if a['role']!=b['role']:sim[i,j]=sim[j,i]=0.;continue
                if a['anchor'] is not None or b['anchor'] is not None:
                    sim[i,j]=sim[j,i]=float(a['anchor'] is not None and a['anchor']==b['anchor'])
                elif a['subject_guard']!=b['subject_guard']:sim[i,j]=sim[j,i]=0.
        return self.labels(sim,threshold)

    def state_labels(self,units,threshold):
        sim=self.similarities(units,'state_text')
        for i,a in enumerate(units):
            for j in range(i):
                b=units[j]
                if a['exact_state'] is not None or b['exact_state'] is not None:
                    sim[i,j]=sim[j,i]=float(a['exact_state'] is not None and a['exact_state']==b['exact_state'])
                elif a['state_guard']!=b['state_guard']:sim[i,j]=sim[j,i]=0.
        return self.labels(sim,threshold)

    def compare(self,samples,topic_threshold=.60,state_threshold=.75):
        if len(samples) < 2:
            raise ValueError('At least two independent reports are required.')
        # Deterministic input order independent of sentence order/sample order.
        units=sorted([dict(u,sample=i) for i,s in enumerate(samples) for u in s],key=lambda u:(u['role'],str(u['anchor']),u['topic_text'],u['state_text'],u['sample']))
        if not units:return None,[]
        labels=self.topic_labels(units,topic_threshold)
        topics=[]
        for topic in sorted(set(labels)):
            group=[u for u,l in zip(units,labels) if l==topic]
            labels_s=self.state_labels(group,state_threshold)
            states = [
                sorted({int(label) for unit, label in zip(group, labels_s) if unit['sample'] == i})
                for i in range(len(samples))
            ]
            # [] is a semantic non-mention observation within valid native
            # sections, never a structural parse failure or an omitted N.
            topics.append(dict(topic=int(topic),role=group[0]['role'],anchor=group[0]['anchor'],
                               states=states,H_nats=state_entropy(states),
                               observations=[dict(sample=u['sample']+1,text=u['text'],state_cluster=int(l),state_guard=u['state_guard']) for u,l in zip(group,labels_s)]))
        return float(np.mean([t['H_nats'] for t in topics])),topics

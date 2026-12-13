"""Map ORIGINAL byte-level BPE output tokens to JSON scalar-value spans.

No re-tokenization or invented risk-source section. Numbers/booleans/null are
diagnostic values too. A token touching a value belongs to that value; merged
quote/syntax bytes are unavoidable at the BPE boundary and are documented.
"""
import json
import re

SECTION_KEYS = {
    'risk_summary': 'risk_summary', 'Risk_Assessment': 'risk_summary',
    'scoring_logic': 'scoring_logic', 'Rule_based_Evidence_Chain': 'scoring_logic',
    'risk_source_interpretation': 'risk_source_interpretation',
    'Risk_Source_Interpretation': 'risk_source_interpretation',
    'improvements': 'improvements', 'Corrective_Recommendations': 'improvements',
    'evidence_limits': 'evidence_limits',
}


def scalar_spans(text):
    start=text.index('{')
    obj,end=json.JSONDecoder().raw_decode(text,start)
    assert isinstance(obj,dict)
    spans=[]

    def ws(i):
        while i<len(text) and text[i].isspace():i+=1
        return i

    def walk(i,path):
        i=ws(i)
        if text[i]=='{':
            i=ws(i+1)
            if text[i]=='}':return i+1
            while True:
                assert text[i]=='"'
                key,i=json.decoder.scanstring(text,i+1,True)
                i=ws(i);assert text[i]==':'
                i=ws(walk(i+1,path+(key,)))
                if text[i]=='}':return i+1
                assert text[i]==',';i=ws(i+1)
        if text[i]=='[':
            i=ws(i+1);index=0
            if text[i]==']':return i+1
            while True:
                i=ws(walk(i,path+(index,)));index+=1
                if text[i]==']':return i+1
                assert text[i]==',';i=ws(i+1)
        if text[i]=='"':
            _,j=json.decoder.scanstring(text,i+1,True)
            if j-1>i+1:spans.append(dict(start=i+1,end=j-1,path=path))
            return j
        match=re.match(r'-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null',text[i:])
        assert match,repr(text[i:i+40])
        j=i+match.end();spans.append(dict(start=i,end=j,path=path));return j

    assert walk(start,())==end
    return obj,spans


def byte_decoder():
    bs=list(range(ord('!'),ord('~')+1))+list(range(ord('¡'),ord('¬')+1))+list(range(ord('®'),ord('ÿ')+1))
    cs=bs[:];extra=0
    for b in range(256):
        if b not in bs:bs.append(b);cs.append(256+extra);extra+=1
    return {chr(c):b for b,c in zip(bs,cs)}


def token_content_masks(tokenizer,ids):
    reverse=byte_decoder();special=set(tokenizer.all_special_ids)
    raw_tokens=tokenizer.convert_ids_to_tokens(ids)
    pieces=[t.encode('utf-8') if tid in special else bytes(reverse[c] for c in t)
            for tid,t in zip(ids,raw_tokens)]
    body=b''.join(pieces)
    text=tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    assert body.decode('utf-8',errors='strict')==text,'Original token byte alignment failed'
    obj,spans=scalar_spans(text)
    offsets=[0]
    for c in text:offsets.append(offsets[-1]+len(c.encode('utf-8')))
    for span in spans:
        span['start_byte']=offsets[span['start']];span['end_byte']=offsets[span['end']]
    result=[];position=0;cursor=0
    for i,(tid,piece) in enumerate(zip(ids,pieces)):
        end=position+len(piece)
        while cursor<len(spans) and spans[cursor]['end_byte']<=position:cursor+=1
        hits=[];j=cursor
        while j<len(spans) and spans[j]['start_byte']<end:
            if spans[j]['end_byte']>position:hits.append(spans[j])
            j+=1
        sections=sorted({SECTION_KEYS.get(s['path'][0],'other_content') for s in hits})
        assert len(sections)<=1,'Token crossing different sections must be audited'
        result.append(dict(index=i,token_id=tid,token=raw_tokens[i],
            token_text=piece.decode('utf-8',errors='replace'),start_byte=position,end_byte=end,
            valid_output=tid not in special,content=bool(hits) and tid not in special,
            section=sections[0] if sections and tid not in special else None,
            paths=[list(s['path']) for s in hits]))
        position=end
    return result,dict(top_level_keys=list(obj),scalar_spans=len(spans),
        original_token_bytes_verified=True,section_present={s:s in [SECTION_KEYS.get(k) for k in obj] for s in set(SECTION_KEYS.values())})

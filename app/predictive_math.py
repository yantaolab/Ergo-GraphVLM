"""Full-vocabulary predictive entropy; no normalization or sampling warpers."""

def entropy_from_logits(logits,torch,block=32):
    values=[];mass=[]
    for i in range(0,logits.shape[1],block):
        z=logits[0,i:i+block,:].float()
        logp=torch.log_softmax(z,dim=-1)
        p=logp.exp()
        h=-(p*logp).sum(dim=-1)
        assert torch.isfinite(h).all() and (h>=-1e-6).all()
        values.extend(h.double().cpu().tolist());mass.extend(p.sum(dim=-1).cpu().tolist())
        del z,logp,p,h
    assert max(abs(v-1) for v in mass)<2e-5
    return values,max(abs(v-1) for v in mass)

def extend_inputs(inputs,ids,torch):
    batch=dict(inputs)
    suffix=torch.tensor([ids[:-1]],dtype=inputs['input_ids'].dtype,device=inputs['input_ids'].device)
    batch['input_ids']=torch.cat([inputs['input_ids'],suffix],dim=1)
    for key,value in inputs.items():
        if key=='input_ids':continue
        if key in ['attention_mask','mm_token_type_ids','token_type_ids']:
            fill=1 if key=='attention_mask' else 0
            extra=torch.full((1,len(ids)-1),fill,dtype=value.dtype,device=value.device)
            batch[key]=torch.cat([value,extra],dim=1)
        elif key=='position_ids':
            raise RuntimeError('Explicit position IDs require audited multimodal extension')
    return batch

def average(trace,predicate):
    selected=[r['H_nats'] for r in trace if predicate(r)]
    return dict(mean=sum(selected)/len(selected) if selected else None,n=len(selected))

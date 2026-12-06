import argparse, collections, hashlib, json, pathlib, random, re

SEED=20261127
ORDER_SEED=20261128

def write_jsonl(path, records):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in records),encoding='utf-8')

def render(tokens):
    # Deterministic presentation-only whitespace normalization; no lexical correction.
    s=' '.join(tokens)
    s=re.sub(r'\s+([,.;:!?%])',r'\1',s)
    s=re.sub(r'([\(\[\{])\s+',r'\1',s)
    s=re.sub(r'\s+([\)\]\}])',r'\1',s)
    s=re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b",r'\1',s)
    return s

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True,type=pathlib.Path); ap.add_argument('--design',required=True,type=pathlib.Path); ap.add_argument('--out',required=True,type=pathlib.Path); args=ap.parse_args()
    out=args.out; blind=out/'blind'; private=out/'private'; blind.mkdir(parents=True,exist_ok=True); private.mkdir(parents=True,exist_ok=True)
    source=[json.loads(l) for l in args.input.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    assert len(source)==251 and len({x['sample_id'] for x in source})==251
    groups=collections.defaultdict(list)
    for r in sorted(source,key=lambda r:r['sample_id']):
        assert r['token_count']==len(r['original_tokens'])
        groups[tuple(r['original_tokens'])].append(r)
    rng=random.Random(SEED)
    selected=[rng.choice(g) for g in rng.sample(sorted(groups.values(),key=lambda g:g[0]['sample_id']),40)]
    selected.sort(key=lambda r:r['sample_id']); data={r['sample_id']:r for r in selected}
    assert len(groups)==209 and len(data)==40
    designs=collections.defaultdict(list); purposes={}
    for line in args.design.read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        fields=line.split('|')
        if len(fields)==2:
            sid,purpose=fields; assert sid in data and sid not in purposes; purposes[sid]=purpose
        else:
            assert len(fields)==3; kind,src,dst=fields; designs[sid].append((kind,src,dst))
    assert set(purposes)==set(data)
    raw=[]
    for sid,r in data.items():
        t=r['original_tokens']; edits=designs[sid]
        assert len(edits)==5 and sum(k=='Meaning-preserving' for k,_,_ in edits)==1
        for kind,src,dst in edits:
            a,b=src.split(),dst.split(); hits=[j for j in range(len(t)-len(a)+1) if t[j:j+len(a)]==a]; assert len(hits)==1,(sid,src,hits)
            start=hits[0]; p=0; s=0
            # Trim common boundary words for score alignment; sentence-initial case normalization is ignored.
            while p<min(len(a),len(b)) and a[p].casefold()==b[p].casefold(): p+=1
            while s<min(len(a),len(b))-p and a[-1-s].casefold()==b[-1-s].casefold(): s+=1
            end=len(a)-s; bend=len(b)-s
            target=list(range(start+p,start+end)); lexical=[i for i in target if any(c.isalnum() for c in t[i]) or t[i]=="n't"]
            assert lexical,(sid,src,dst,target)
            if kind=='Deletion': assert not b[p:bend],(sid,src,dst)
            modified=t[:start]+b+t[start+len(a):]; assert modified!=t and render(modified)!=render(t)
            raw.append({'sample_id':sid,'topic':r['topic'],'purpose':purposes[sid],'operation':kind,'is_preservation_control':kind=='Meaning-preserving','source_anchor_start_0based':start,'source_anchor_end_exclusive_0based':start+len(a),'source_anchor_tokens':a,'replacement_tokens':b,'target_span_indices_0based':target,'score_target_indices_0based':lexical,'score_target_indices_1based':[i+1 for i in lexical],'score_target_tokens':[t[i] for i in lexical],'changed_source_tokens':a[p:end],'changed_replacement_tokens':b[p:bend],'original_token_count':len(t),'original_text':render(t),'modified_text':render(modified),'modified_tokens':modified})
    random.Random(ORDER_SEED).shuffle(raw)
    for i,r in enumerate(raw,1): r['case_id']=f'CF{i:03d}'
    public=[{k:r[k] for k in ('case_id','topic','purpose','original_text','modified_text')} for r in raw]
    assert len(public)==200 and len({r['case_id'] for r in public})==200
    write_jsonl(blind/'全部盲评输入.jsonl',public)
    write_jsonl(private/'40条抽样原始数据.jsonl',selected)
    write_jsonl(private/'200条扰动及Token映射.jsonl',raw)
    counts=collections.Counter(r['operation'] for r in raw)
    meta={'source_sha256':hashlib.sha256(args.input.read_bytes()).hexdigest(),'source_rows':len(source),'unique_exact_token_sequences':len(groups),'sampling_seed':SEED,'ordering_seed':ORDER_SEED,'sample_count':len(data),'topic_count':len({r['topic'] for r in selected}),'case_count':len(raw),'candidate_cases':sum(not r['is_preservation_control'] for r in raw),'preservation_controls':sum(r['is_preservation_control'] for r in raw),'operation_counts':dict(counts),'selected_sample_ids':list(data),'multi_token_target_cases':sum(len(r['score_target_indices_0based'])>1 for r in raw)}
    (private/'抽样及构造记录.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    # Human-readable, non-blind audit.
    audit=['case_id\tsample_id\toperation\ttarget_indices_0based\ttarget_tokens\treplacement_tokens']
    for r in sorted(raw,key=lambda r:(r['sample_id'],r['case_id'])):
        audit.append('\t'.join([r['case_id'],r['sample_id'],r['operation'],','.join(map(str,r['score_target_indices_0based'])),' '.join(r['score_target_tokens']),' '.join(r['changed_replacement_tokens'])]))
    (private/'扰动映射速查.tsv').write_text('\n'.join(audit)+'\n',encoding='utf-8')
    print(json.dumps(meta,ensure_ascii=False,indent=2))

if __name__=='__main__': main()

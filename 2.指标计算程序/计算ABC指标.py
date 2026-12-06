#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate fixed 251-sample experiments against VAST proxy weights only."""
import argparse,csv,hashlib,itertools,json,math,warnings
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon,spearmanr,t
from sklearn.metrics import ndcg_score,average_precision_score,roc_auc_score
ROOT=Path(__file__).resolve().parent.parent
REL_TYPES = {'target','negation','modality','quantifier','scope','attribution','causality','condition','contrast','comparison','value','norm_action','rhetoric','other'}
LINK_TYPES = {'support','restriction','contrast','attribution','condition','causality','other'}
THREE_NO = {'incompleteness','inconsistency','imprecision'}
SPECIAL_CASES = {'quotation','sarcasm','cross_sentence_reference'}
PAIR_NAMES = (('B','A'),('C','A'),('B','C'))
SEED=20260906
BOOT=5000


def jsonl(text, name):
 rows=[]
 for lineno, line in enumerate(text.splitlines(),1):
  if not line.strip(): continue
  try: rows.append(json.loads(line))
  except json.JSONDecodeError as e: raise AssertionError(f'{name}: line {lineno}: {e}') from e
 return rows


def valid_indices(arr,n,location):
 assert isinstance(arr,list) and len(arr)<=8, (location,'list > 8 or not a list')
 assert all(type(x)==int and 0<=x<n for x in arr), (location,'out of range')
 return len(arr)!=len(set(arr))


def valid_method(data,cond,n,sid):
 if cond=='A':
  assert 'method_analysis' not in data, (sid, 'A has method_analysis')
  return False
 m=data.get('method_analysis')
 assert isinstance(m,dict),sid
 duplicate=False
 if cond=='B':
  assert set(m)=={'P','element_indices','conversions','space_indices','three_no'},(sid,m.keys())
  assert isinstance(m['P'],str) and len(m['P'].split())<=25, (sid,'P wordcount')
  assert set(m['element_indices'])=={'D','I','K','W','P'},sid
  assert set(m['space_indices'])=={'ConC','ConN','SemA','ConS'},sid
  for key in ('element_indices','space_indices'):
   for group,arr in m[key].items(): duplicate|=valid_indices(arr,n,f'{sid}.{key}.{group}')
  assert isinstance(m['conversions'],list) and len(m['conversions'])<=3,(sid,'too many conversions')
  for c in m['conversions']:
   assert set(c)=={'input','output','support_indices'},sid
   assert isinstance(c['input'],list) and 1<=len(c['input'])<=5 and len(set(c['input']))==len(c['input']) and all(v in ('D','I','K','W','P') for v in c['input']),sid
   assert c['output'] in ('D','I','K','W','P'),sid
   duplicate|=valid_indices(c['support_indices'],n,sid+'.conversion_support')
  assert isinstance(m['three_no'],list) and set(m['three_no'])<=THREE_NO,sid
 if cond=='C':
  assert set(m)=={'main_claim','cue_indices','argument_links','inspection_indices','special_cases'},(sid,m.keys())
  assert isinstance(m['main_claim'],str) and len(m['main_claim'].split())<=25,(sid,'main_claim')
  assert set(m['cue_indices'])=={'topic_entity','main_predicate','logical_operator','qualifier','supporting_evidence'},sid
  assert set(m['inspection_indices'])=={'reference','syntax_scope','argument_flow','pragmatic_cues'},sid
  for key in ('cue_indices','inspection_indices'):
   for group,arr in m[key].items(): duplicate|=valid_indices(arr,n,f'{sid}.{key}.{group}')
  assert isinstance(m['argument_links'],list) and len(m['argument_links'])<=3,(sid,'argument_links')
  for c in m['argument_links']:
   assert set(c)=={'link_type','support_indices'} and c['link_type'] in LINK_TYPES,sid
   duplicate|=valid_indices(c['support_indices'],n,sid+'.argument_support')
  assert isinstance(m['special_cases'],list) and set(m['special_cases'])<=SPECIAL_CASES,sid
 return duplicate


def evaluate(weights,score):
 y=np.array(weights,dtype=float)
 s=np.array(score,dtype=float)
 pos=y>0
 pred=s>=5
 npos=int(pos.sum())
 n_pred=int(pred.sum())
 tp=int(np.logical_and(pos,pred).sum())
 assert npos>0 and npos<len(y)
 ndcg=float(ndcg_score(y[None,:],s[None,:],ignore_ties=False))
 f1=2*tp/(npos+n_pred) if npos+n_pred else 0.0
 precision=tp/n_pred if n_pred else 0.0
 recall=tp/npos
 k=min(len(s),max(1,(len(s)*25+50)//100))
 rem=k
 expected_tp=0.0
 for value in range(9,-1,-1):
  bucket=s==value
  count=int(bucket.sum())
  if count==0: continue
  take=min(rem,count)
  expected_tp+=float(pos[bucket].sum())*take/count
  rem-=take
  if rem==0:break
 fixed_f1=2*expected_tp/(k+npos)
 rho=spearmanr(y,s).statistic
 return {'ndcg':ndcg,'f1_5':f1,'fixed25_f1':fixed_f1,
         'ap':float(average_precision_score(pos,s)),
         'auc':float(roc_auc_score(pos,s)),
         'spearman':float(rho) if np.isfinite(rho) else 0.0,
         'precision_5':precision,'recall_5':recall,'coverage_5':n_pred/len(s),
         'fixed25_coverage':k/len(s)}


def holm(ps):
 ordered=np.argsort(ps)
 out=[0.0]*len(ps)
 running=0.0
 for j,idx in enumerate(ordered):
  running=max(running,min(1.,(len(ps)-j)*ps[idx]))
  out[int(idx)]=running
 return out


def pair_test(a,b,seed=SEED):
 diff=np.array(a,dtype=float)-np.array(b,dtype=float)
 rng=np.random.default_rng(seed)
 means=np.mean(diff[rng.integers(0,len(diff),size=(BOOT,len(diff)))],axis=1)
 p=1.0 if np.all(diff==0) else float(wilcoxon(diff,zero_method='wilcox',alternative='two-sided').pvalue)
 return {'delta':float(diff.mean()),'ci_low':float(np.quantile(means,.025)),
         'ci_high':float(np.quantile(means,.975)), 'p_raw':p,
         'n_pos':int(np.sum(diff>0)), 'n_neg':int(np.sum(diff<0)), 'n_equal':int(np.sum(diff==0))}



MAIN=('ndcg','f1_5','fixed25_f1')
def read(path):return jsonl(path.read_text(encoding='utf-8-sig'),str(path))
def put_tsv(path,records):
 if not records:return
 fields=list(dict.fromkeys(k for r in records for k in r))
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,delimiter='\t');w.writeheader();w.writerows(records)
def put_jsonl(path,records):path.write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in records),encoding='utf-8')
def audit_scores(scores,topics,clusters):
 flat=np.concatenate(scores);pairs=[(i,j) for c in clusters for i,j in itertools.combinations(c,2) if topics[i]!=topics[j]]
 total=sum(len(scores[i]) for i,j in pairs)
 return dict(n_samples=len(scores),n_tokens=int(flat.size),mean_score=float(flat.mean()),pooled_ge5=float((flat>=5).mean()),pooled_ge8=float((flat>=8).mean()),topic_pairs=len(pairs),identical_topic_pairs=sum(int(np.array_equal(scores[i],scores[j])) for i,j in pairs),topic_token_agreement=sum(int((scores[i]==scores[j]).sum()) for i,j in pairs)/total,topic_mean_abs_difference=sum(float(np.abs(scores[i]-scores[j]).sum()) for i,j in pairs)/total,**{f'score_{i}_count':int((flat==i).sum()) for i in range(10)})
def extended_metrics(y,s):
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');out=evaluate(y,s)
 y=np.asarray(y,float);s=np.asarray(s,float);pos=y>0
 def exp_tp(k):
  left=k;tp=0.0
  for val in sorted(set(s),reverse=True):
   mask=s==val;cnt=int(mask.sum());take=min(left,cnt);tp+=int(pos[mask].sum())*take/cnt;left-=take
   if left==0:break
  return tp
 k=max(1,min(len(s),(len(s)*25+50)//100));tp=exp_tp(k);n_pos=int(pos.sum());order=np.lexsort((np.arange(len(s)),-s))[:n_pos];out.update(fixed25_precision=tp/k,fixed25_recall=tp/n_pos,topk=float(pos[order].sum()/n_pos),topk_expected=exp_tp(n_pos)/n_pos);return out

def baseline_scores(inputs):
 # New 251-only protocol: uniform integer random and normalized smoothed TF-IDF.
 rng=np.random.default_rng(SEED);random=[rng.integers(0,10,x['token_count']) for x in inputs]
 terms=[[w.casefold() for w in x['original_tokens']] for x in inputs];df=Counter(w for tokens in terms for w in set(tokens) if any(c.isalnum() for c in w));tfidf=[]
 for tokens in terms:
  counts=Counter(tokens);v=np.array([counts[w]*(math.log((1+len(terms))/(1+df[w]))+1) if w in df else 0.0 for w in tokens]);tfidf.append(np.floor(9*v/v.max()+0.5).astype(int) if v.max()>0 else np.zeros(len(tokens),int))
 return {'Random':random,'TF-IDF':tfidf}
def cluster_stats(a,b,clusters):
 d=np.asarray(a,float)-np.asarray(b,float);out=pair_test(a,b);sizes=np.array([len(c) for c in clusters]);sums=np.array([d[c].sum() for c in clusters]);g=len(clusters)
 idx=np.random.default_rng(SEED).integers(0,g,size=(BOOT,g));means=sums[idx].sum(axis=1)/sizes[idx].sum(axis=1);u=sums-sizes*d.mean();se=np.sqrt(g/(g-1)*np.sum(u*u))/len(d)
 p=float(2*t.sf(abs(d.mean()/se),g-1)) if se>0 else float(d.mean()==0)
 return dict(**out,n_text_clusters=g,cluster_ci_low=float(np.quantile(means,.025)),cluster_ci_high=float(np.quantile(means,.975)),cluster_p=p)

def main():
 p=argparse.ArgumentParser(description='251-sample VAST proxy evaluation');p.add_argument('--manifest',default='2.指标计算程序/运行清单.tsv');p.add_argument('--output',default='5.实验计算结果');p.add_argument('--check-only',action='store_true');p.add_argument('--no-baselines',action='store_true');args=p.parse_args();out=ROOT/args.output
 inputs=read(ROOT/'1.251条原始样本/251条实验输入.jsonl');ids=[x['sample_id'] for x in inputs];topics=[x['topic'] for x in inputs]
 assert len(ids)==len(set(ids))==251 and len(set(topics))==79 and sum(x['token_count'] for x in inputs)==29528
 assert all(set(x)=={'sample_id','topic','token_count','original_tokens'} and x['token_count']==len(x['original_tokens']) for x in inputs)
 grouped=defaultdict(list)
 for i,x in enumerate(inputs):grouped[tuple(x['original_tokens'])].append(i)
 clusters=list(grouped.values());assert len(clusters)==209
 with (ROOT/args.manifest).open(encoding='utf-8-sig',newline='') as f:manifest=list(csv.DictReader(f,delimiter='\t'))
 assert manifest,'Empty manifest'
 predictions={};audit=[];canonical={};flat_signatures={}
 for e in manifest:
  m,g,r=(e[k].strip() for k in ('model','group','run'));key=(m,g,r);assert m and m not in ('Random','TF-IDF','All-models') and g in 'ABC' and len(g)==1 and r and key not in predictions,e
  f=ROOT/e['file'];rows=read(f);assert len(rows)==251 and [x['sample_id'] for x in rows]==ids,(str(f),'wrong count or sample ID/order')
  scores=[];dup=0;rc=Counter();selfconv=0
  for x,row in zip(inputs,rows):
   sid=x['sample_id'];n=x['token_count'];core=row['core_output'];assert set(row)==({'sample_id','core_output'} if g=='A' else {'sample_id','core_output','method_analysis'}),(str(f),sid,'schema');assert set(core)=={'importance_scores','boundary_summary','critical_relation_types'},sid
   s=core['importance_scores'];rel=core['critical_relation_types'];assert isinstance(s,list) and len(s)==n and all(type(v)==int and 0<=v<=9 for v in s),(str(f),sid,'score length/range')
   assert isinstance(core['boundary_summary'],str) and core['boundary_summary'].strip(),sid;assert isinstance(rel,list) and len(rel)<=4 and set(rel)<=REL_TYPES,sid
   dup+=int(valid_method(row,g,n,sid));rc.update(set(rel));scores.append(np.asarray(s,int))
   if g=='B':selfconv+=sum(c['output'] in c['input'] for c in row['method_analysis']['conversions'])
  sig=hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest();ss=hashlib.sha256(np.concatenate(scores).astype(np.uint8).tobytes()).hexdigest();name='/'.join(key)
  audit.append(dict(model=m,group=g,run=r,file=e['file'],sha256=hashlib.sha256(f.read_bytes()).hexdigest(),duplicate_json_of=canonical.get(sig,''),duplicate_scores_of=flat_signatures.get(ss,''),duplicate_index_list_samples=dup,self_type_conversions=selfconv,**audit_scores(scores,topics,clusters),**{f'relation_{k}':rc[k] for k in sorted(REL_TYPES)}));canonical.setdefault(sig,name);flat_signatures.setdefault(ss,name);predictions[key]=scores
 out.mkdir(parents=True,exist_ok=True);put_tsv(out/'数据完整性与评分诊断.tsv',audit);print('Validated',len(predictions),'files',flush=True)
 if args.check_only:return
 if any(r['duplicate_scores_of'] for r in audit):raise ValueError('Duplicate score arrays. See audit and remove duplicate runs.')
 if not args.no_baselines:
  bd=out/'251条重新计算基线';bd.mkdir(exist_ok=True)
  for m,scores in baseline_scores(inputs).items():
   predictions[m,'baseline','1']=scores;put_jsonl(bd/f'{m}.jsonl',[{'sample_id':sid,'core_output':{'importance_scores':s.tolist(),'boundary_summary':m+' baseline','critical_relation_types':[]}} for sid,s in zip(ids,scores)])
 refs=read(ROOT/'1.251条原始样本/251条VAST参考权重.jsonl');assert len(refs)==251
 for x,y in zip(inputs,refs):
  assert set(y)==set(x)|{'vast_weights'} and all(x[k]==y[k] for k in x);assert len(y['vast_weights'])==x['token_count'] and all(isinstance(w,(int,float)) and math.isfinite(w) and w>=0 for w in y['vast_weights']);assert 0<sum(w>0 for w in y['vast_weights'])<x['token_count']
 weights=[x['vast_weights'] for x in refs];per=[];summ=[];sweep=[];stats={};metrics=None
 for (m,g,r),scores in predictions.items():
  ds=[extended_metrics(y,s) for y,s in zip(weights,scores)];metrics=list(ds[0]);mat=np.array([[d[k] for k in metrics] for d in ds]);stats[m,g,r]=mat
  for x,d in zip(inputs,ds):per.append(dict(model=m,group=g,run=r,sample_id=x['sample_id'],topic=x['topic'],token_count=x['token_count'],**d))
  summ.append(dict(model=m,group=g,run=r,**dict(zip(metrics,mat.mean(axis=0))),**audit_scores(scores,topics,clusters)))
  for thr in range(1,10):
   vals=[]
   for y,s in zip(weights,scores):
    pos=np.asarray(y)>0;pred=s>=thr;tp=int((pos&pred).sum());n=int(pred.sum());q=int(pos.sum());vals.append([tp/n if n else 0,tp/q,2*tp/(q+n),n/len(s)])
   sweep.append(dict(model=m,group=g,run=r,threshold=thr,**dict(zip(['precision','recall','f1','coverage'],np.mean(vals,axis=0)))))
 put_tsv(out/'逐样本详细指标.tsv',per);put_tsv(out/'各次实验详细指标.tsv',summ);put_tsv(out/'阈值1至9敏感性.tsv',sweep)
 by=defaultdict(list)
 for (m,g,r),mat in stats.items():by[m,g].append(mat)
 avg={k:np.mean(v,axis=0) for k,v in by.items()};means=[]
 for (m,g),mat in avg.items():
  runs=by[m,g];rm=np.array([v.mean(axis=0) for v in runs]);means.append(dict(model=m,group=g,n_runs=len(runs),n_samples=251,**dict(zip(metrics,mat.mean(axis=0))),**{f'{k}_run_sd':float(rm[:,i].std(ddof=1)) if len(runs)>1 else '' for i,k in enumerate(metrics)}))
 complete=sorted({m for m,g in avg if all((m,c) in avg for c in 'ABC')})
 if len(complete)>1:
  for g in 'ABC':
   mat=np.mean([avg[m,g] for m in complete],axis=0);avg['All-models',g]=mat;means.append(dict(model='All-models',group=g,n_runs='fixed model mean',n_samples=251,**dict(zip(metrics,mat.mean(axis=0)))))
 put_tsv(out/'各组重复实验平均与标准差.tsv',means)
 comp=[];topicrows=[];topicstats=[];topicmap=defaultdict(list)
 for i,tpc in enumerate(topics):topicmap[tpc].append(i)
 def compare(family,label,ka,kb):
  for met in MAIN:
   j=metrics.index(met);a=avg[ka][:,j];b=avg[kb][:,j];diff=a-b;comp.append(dict(family=family,contrast=label,metric=met,n_samples=251,**cluster_stats(a,b,clusters)));v=[]
   for tpc,ix in sorted(topicmap.items()):
    d=float(diff[ix].mean());v.append(d);topicrows.append(dict(family=family,contrast=label,metric=met,topic=tpc,n_samples=len(ix),delta=d))
   topicstats.append(dict(family=family,contrast=label,metric=met,n_topics=len(v),**pair_test(v,np.zeros(len(v)))))
 for m in sorted({m for m,g in avg if g!='baseline'}):
  for a,b in PAIR_NAMES:
   if (m,a) in avg and (m,b) in avg:compare(m,a+'-'+b,(m,a),(m,b))
 for a,b in itertools.combinations(complete,2):
  for g in 'ABC':compare('Cross:'+b+'-'+a,g,(b,g),(a,g))
 for bl in ('Random','TF-IDF'):
  if (bl,'baseline') in avg:
   for m in complete:
    for g in 'ABC':compare(m+' vs '+bl,g,(m,g),(bl,'baseline'))
 for fam in sorted({r['family'] for r in comp}):
  for fixed in (False,True):
   sub=[r for r in comp if r['family']==fam and (r['metric']=='fixed25_f1')==fixed]
   for k in ('p_raw','cluster_p'):
    for row,pa in zip(sub,holm([r[k] for r in sub])):row[k+'_holm']=pa
   sub=[r for r in topicstats if r['family']==fam and (r['metric']=='fixed25_f1')==fixed]
   for row,pa in zip(sub,holm([r['p_raw'] for r in sub])):row['p_holm']=pa
 put_tsv(out/'配对检验及原文聚类稳健性.tsv',comp);put_tsv(out/'79话题逐话题差异.tsv',topicrows);put_tsv(out/'79话题聚合检验.tsv',topicstats)
 (out/'计算说明.json').write_text(json.dumps(dict(n_samples=251,n_tokens=29528,n_topics=79,n_distinct_texts=209,reference='VAST proxy weights only',seed=SEED,bootstrap_resamples=BOOT,positive_reference='vast_weights > 0',predicted_protection='importance_scores >= 5',fixed_budget='round-half-up 25% per sample; expected uniform ties',aggregation='macro sample means; repeated runs averaged per sample; fixed models equally weighted',models=complete,manifest=str(args.manifest),baselines=not args.no_baselines),ensure_ascii=False,indent=2),encoding='utf-8');print('Completed',out,flush=True)
if __name__=='__main__':main()

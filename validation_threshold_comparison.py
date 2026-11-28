#!/usr/bin/env python3
"""Tune on English validation scores; evaluate paired test F1 and recall."""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from matched_operating_analysis import NAMES, DEFAULT_TEST, read, validate_alignment, score_order, interval

ROOT = Path(__file__).resolve().parent


def select_median_f1_threshold(labels, scores, resamples, seed):
    """Bootstrap rows, maximize F1; tie-break using middle of tied score range."""
    order, ends = score_order(scores)
    score_values = scores[order][ends]
    if not 0 < int(labels.sum()) < len(labels):
        raise ValueError('Validation set must contain both classes')
    rng = np.random.default_rng(seed)
    choices = np.empty(resamples)
    n = len(labels)
    for start in range(0, resamples, 64):
        size = min(64, resamples-start)
        weights = rng.multinomial(n, np.full(n,1/n), size=size).astype(np.int32)[:,order]
        selected = np.cumsum(weights, axis=1, dtype=np.int32)[:,ends]
        tp = np.cumsum(weights*labels[order],axis=1,dtype=np.int32)[:,ends]
        positives = tp[:,-1,None]
        f1 = np.divide(2*tp, selected+positives, out=np.zeros_like(tp,dtype=float), where=(selected+positives)>0)
        group_weight = np.diff(np.concatenate((np.zeros((size,1),dtype=np.int32),selected),axis=1),axis=1)
        # Resampling can omit distinct scores; excluded scores are not candidates.
        f1[group_weight == 0] = -1
        maxima = f1.max(axis=1, keepdims=True)
        tied = np.isclose(f1, maxima, rtol=0, atol=1e-15)
        for j in range(size):
            valid = score_values[tied[j]]
            choices[start+j] = (valid.min()+valid.max())/2
    return float(np.median(choices)), [float(v) for v in np.quantile(choices,[.025,.975])]


def val_metrics(labels,scores,threshold):
    p = scores >= threshold
    tp=int(((labels==1)&p).sum()); fp=int(((labels==0)&p).sum()); fn=int(((labels==1)&~p).sum())
    return {'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            'precision':tp/(tp+fp) if tp+fp else None, 'recall':tp/(tp+fn) if tp+fn else None}


def precision_threshold(labels,scores,target):
    order,ends=score_order(scores)
    tp=np.cumsum(labels[order],dtype=np.int64)[ends]
    predicted=ends+1
    valid=np.flatnonzero((tp/predicted >= target) & (predicted > 0))
    if not len(valid): return None
    best_tp=tp[valid].max()
    # Highest threshold among choices with maximal recall.
    best=valid[np.flatnonzero(tp[valid]==best_tp)[0]]
    return float(scores[order][ends[best]])


def model_names(spec, p):
    d=dict(spec)
    if len(spec)!=3 or set(d)!=set(NAMES): p.error('Provide Original, FFT and LoRA exactly once')
    return {k:Path(v) for k,v in d.items()}


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation',nargs=2,action='append',metavar=('MODEL','CSV'),required=True)
    p.add_argument('--test',nargs=2,action='append',metavar=('MODEL','CSV'))
    p.add_argument('--validation-reference',type=Path,default=ROOT/'data/validation.csv')
    p.add_argument('--resamples',type=int,default=10000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--precision-target',type=float,default=.99)
    p.add_argument('--output',type=Path,default=ROOT/'bootstrap-results/english-validation-threshold-comparison.json')
    a=p.parse_args()
    if a.resamples<1 or not 0<a.precision_target<=1:p.error('Invalid resamples or precision target')
    if a.output.exists():p.error('Output exists; choose another path')
    vp=model_names(a.validation,p); tp=model_names(a.test,p) if a.test else DEFAULT_TEST
    vals={k:read(v) for k,v in vp.items()}; tests={k:read(v) for k,v in tp.items()}
    validate_alignment(vals);validate_alignment(tests)
    with a.validation_reference.open(encoding='utf-8-sig',newline='') as f: ref=list(csv.DictReader(f))
    if len(ref)!=len(vals['Original'][0]) or any(r['body']!=b or float(r['label'])!=int(y) for r,b,y in zip(ref,vals['Original'][0],vals['Original'][1])):
        raise ValueError('Validation scores do not match the English validation CSV row-for-row')
    if vals['Original'][0] == tests['Original'][0]:raise ValueError('Validation and test inputs are identical')
    vt=vals['Original'][1]; y=tests['Original'][1]
    if not 0 < y.sum() < len(y): raise ValueError('Test data must contain both classes')
    thresholds={}; sensitivity={}
    for model in NAMES:
        print('Tuning validation:',model,flush=True)
        threshold,spread=select_median_f1_threshold(vt,vals[model][2],a.resamples,a.seed)
        thresholds[model]={'threshold':threshold,'bootstrap_threshold_95_percentile':spread,'validation':val_metrics(vt,vals[model][2],threshold)}
        threshold_p=precision_threshold(vt,vals[model][2],a.precision_target)
        sensitivity[model]={'threshold':threshold_p,'validation':val_metrics(vt,vals[model][2],threshold_p) if threshold_p is not None else None}
    definitions={'validation_f1':{m:thresholds[m]['threshold'] for m in NAMES},
                 'fixed_0_5':{m:.5 for m in NAMES},
                 'validation_precision':{m:sensitivity[m]['threshold'] for m in NAMES}}
    result={'rule':'median over bootstrapped validation sets of F1-maximizing unique score; midpoint of tied threshold range',
            'sensitivity_rule':f'maximize validation recall subject to precision >= {a.precision_target}; highest threshold breaks recall ties',
            'validation_count':len(vt),'test_count':len(y),'resamples':a.resamples,'seed':a.seed,'confidence_level':.95,
            'thresholds':thresholds,'sensitivity_thresholds':sensitivity,'results':{},
            'validation_files':{k:{'path':str(v),'sha256':sha(v)} for k,v in vp.items()},
            'test_files':{k:{'path':str(v),'sha256':sha(v)} for k,v in tp.items()},
            'notes':['Test CIs are paired unstratified row-bootstrap percentile intervals, with validation thresholds fixed.',
                     'Threshold uncertainty is shown separately; test CIs do not incorporate training or tuning uncertainty.',
                     'Confidence intervals are unadjusted for multiple comparisons.',
                     'Repeated and related English rows violate row-independence assumptions; interpret intervals with caution.',
                     'Equal validation precision targets do not guarantee equal test precision or equal false-positive rates.']}
    n=len(y); rng=np.random.default_rng(a.seed)
    for setting,model_thresholds in definitions.items():
        metric='recall' if setting=='validation_precision' else 'f1'
        draws={m:np.full(a.resamples,np.nan) for m in NAMES}; points={}
        preds={m:tests[m][2]>=t if t is not None else None for m,t in model_thresholds.items()}
        for m in NAMES: points[m]=val_metrics(y,tests[m][2],model_thresholds[m])[metric] if model_thresholds[m] is not None else None
        for start in range(0,a.resamples,64):
            size=min(64,a.resamples-start); w=rng.multinomial(n,np.full(n,1/n),size=size).astype(np.int32)
            for m,pred in preds.items():
                if pred is None:continue
                true=w[:,(y==1)&pred].sum(axis=1); fn=w[:,(y==1)&~pred].sum(axis=1)
                den=true+fn if metric=='recall' else 2*true+fn+w[:,(y==0)&pred].sum(axis=1)
                numerator=true if metric=='recall' else 2*true
                draws[m][start:start+size]=np.divide(numerator,den,out=np.full(size,np.nan),where=den!=0)
        models={m:{'estimate':points[m], **interval(draws[m]), 'test_metrics':val_metrics(y,tests[m][2],model_thresholds[m]) if model_thresholds[m] is not None else None} for m in NAMES}
        pairs={}
        for m1,m2 in combinations(NAMES,2):
            diff=None if points[m1] is None or points[m2] is None else points[m2]-points[m1]
            pairs[m1+' vs '+m2]={'difference_b_minus_a':diff,**interval(draws[m2]-draws[m1])}
        result['results'][setting]={'metric':metric,'models':models,'paired_comparisons':pairs}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Saved',a.output)

if __name__=='__main__':main()

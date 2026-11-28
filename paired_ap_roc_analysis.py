#!/usr/bin/env python3
"""Paired bootstrap CIs for English average precision and ROC-AUC differences."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from matched_operating_analysis import DEFAULT_TEST, NAMES, read, validate_alignment, score_order, ap_from_weights, interval, pr_curve

ROOT = Path(__file__).resolve().parent


def auc_from_weights(weights, labels, order, ends):
    w = weights[:, order]
    y = labels[order]
    tp = np.cumsum(w * y, axis=1, dtype=np.int32)[:, ends]
    fp = np.cumsum(w * (1-y), axis=1, dtype=np.int32)[:, ends]
    p, n = tp[:, -1], fp[:, -1]
    prior_tp = np.concatenate((np.zeros((len(w),1),dtype=tp.dtype), tp[:,:-1]),axis=1)
    prior_fp = np.concatenate((np.zeros((len(w),1),dtype=fp.dtype), fp[:,:-1]),axis=1)
    area = ((tp.astype(float)+prior_tp) * (fp-prior_fp)).sum(axis=1)
    return np.divide(area, 2*p.astype(float)*n, out=np.full(len(w),np.nan), where=(p>0)&(n>0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resamples',type=int,default=10000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output',type=Path,default=ROOT/'bootstrap-results/english-paired-ap-auc.json')
    args=parser.parse_args()
    if args.resamples<1: parser.error('resamples must be positive')
    if args.output.exists(): parser.error('Output exists; use a new output filename')
    data={name:read(path) for name,path in DEFAULT_TEST.items()}
    validate_alignment(data)
    y=data['Original'][1]; n=len(y)
    if not 0 < y.sum() < n: raise ValueError('Both label classes are required')
    orders={name:score_order(data[name][2]) for name in NAMES}
    estimates={}; samples={name:{'ap':np.empty(args.resamples),'roc_auc':np.empty(args.resamples)} for name in NAMES}
    unit=np.ones((1,n),dtype=np.int32)
    for name in NAMES:
        order,ends=orders[name]
        estimates[name]={'ap':pr_curve(y,data[name][2])[2], 'roc_auc':float(auc_from_weights(unit,y,order,ends)[0])}
    rng=np.random.default_rng(args.seed)
    print(f'Bootstrapping {args.resamples} paired samples from {n} rows',flush=True)
    for start in range(0,args.resamples,64):
        size=min(64,args.resamples-start)
        weights=rng.multinomial(n,np.full(n,1/n),size=size).astype(np.int32)
        for name in NAMES:
            order,ends=orders[name]
            samples[name]['ap'][start:start+size]=ap_from_weights(weights,y,order,ends)
            samples[name]['roc_auc'][start:start+size]=auc_from_weights(weights,y,order,ends)
        if (start//64)%25==0: print(f'Processed {start+size}/{args.resamples}',flush=True)
    out={'method':'paired unstratified row percentile bootstrap', 'resamples':args.resamples,'seed':args.seed,'confidence_level':.95,'count':n,'positive_count':int(y.sum()),
         'inputs':{name:{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for name,path in DEFAULT_TEST.items()},
         'notes':['AP is stepwise average precision, not trapezoidal PR-AUC.', 'Difference is model B minus model A.', 'Intervals are unadjusted for multiple comparisons.', 'Bootstrap assumes independent rows; English repetitions and related records may make intervals too narrow.', 'Models are fixed; training variability is not included.'],
         'models':{},'comparisons':{}}
    for name in NAMES:
        out['models'][name]={metric:{'estimate':estimates[name][metric],**interval(samples[name][metric])} for metric in ('ap','roc_auc')}
    for a,b in combinations(NAMES,2):
        out['comparisons'][a+' vs '+b]={metric:{'difference_b_minus_a':estimates[b][metric]-estimates[a][metric],**interval(samples[b][metric]-samples[a][metric])} for metric in ('ap','roc_auc')}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('Saved',args.output,flush=True)

if __name__=='__main__':main()

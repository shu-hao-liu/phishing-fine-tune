#!/usr/bin/env python3
"""Plot PR curves and paired bootstrap AP; optionally tune F1 on validation scores."""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

csv.field_size_limit(sys.maxsize)
ROOT = Path(__file__).resolve().parent
NAMES = ('Original', 'FFT', 'LoRA')
DEFAULT_TEST = {
    'Original': ROOT/'Original En/Original/final/predict-20261104T231951486566Z/predictions.csv',
    'FFT': ROOT/'FFT/FFT EN/predictions.csv',
    'LoRA': ROOT/'LORA/LORA En/predictions.csv',
}


def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'body', 'label', 'phishing_probability'} <= set(reader.fieldnames or []):
            raise ValueError(f'{path} must contain body, label and phishing_probability')
        rows = list(reader)
    if not rows: raise ValueError(f'{path} has no rows')
    def binary(s):
        if s.strip() in ('1', '1.0'): return 1
        if s.strip() in ('0', '0.0'): return 0
        raise ValueError(f'{path}: unexpected label')
    labels = np.array([binary(r['label']) for r in rows], dtype=np.int8)
    scores = np.array([float(r['phishing_probability']) for r in rows])
    if not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f'{path}: scores must be finite probabilities from 0 to 1')
    return [r['body'] for r in rows], labels, scores


def validate_alignment(data):
    first = data[NAMES[0]]
    for name in NAMES[1:]:
        other = data[name]
        if first[0] != other[0] or not np.array_equal(first[1], other[1]):
            raise ValueError(f'{name}: rows or labels do not align with Original')


def score_order(scores):
    order = np.argsort(-scores, kind='stable')
    s = scores[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s)-1]
    return order, ends


def pr_curve(labels, scores):
    order, ends = score_order(scores)
    sorted_y = labels[order]
    positives = int(labels.sum())
    if positives == 0 or positives == len(labels): raise ValueError('Both classes are required')
    tp = np.cumsum(sorted_y, dtype=np.int64)[ends]
    precision = tp / (ends+1)
    recall = tp / positives
    ap = float(np.sum(np.diff(np.r_[0., recall]) * precision))
    return np.r_[0., recall], np.r_[1., precision], ap


def best_threshold(labels, scores):
    order, ends = score_order(scores)
    tp = np.cumsum(labels[order], dtype=np.int64)[ends]
    predicted = ends + 1
    f1 = 2 * tp / (predicted + labels.sum())
    # Descending order means the first maximum is the highest threshold.
    best = int(np.argmax(f1))
    return float(scores[order][ends[best]]), float(f1[best])


def ap_from_weights(weights, labels, order, ends):
    w = weights[:, order]
    tp = np.cumsum(w * labels[order], axis=1, dtype=np.int32)[:, ends]
    total = np.cumsum(w, axis=1, dtype=np.int32)[:, ends]
    positive = tp[:, -1]
    precision = np.divide(tp, total, out=np.zeros_like(tp, dtype=float), where=total != 0)
    increments = np.diff(np.concatenate((np.zeros((len(w), 1), dtype=tp.dtype), tp), axis=1), axis=1)
    return np.divide((increments * precision).sum(axis=1), positive, out=np.full(len(w), np.nan), where=positive > 0)


def interval(x):
    invalid = int((~np.isfinite(x)).sum())
    return {'confidence_interval': None if invalid else [float(v) for v in np.quantile(x, [.025, .975])], 'undefined_resamples': invalid}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test', action='append', nargs=2, metavar=('MODEL', 'CSV'), help='Override test predictions for each model')
    p.add_argument('--validation', action='append', nargs=2, metavar=('MODEL', 'CSV'), help='Validation predictions; specify all three models')
    p.add_argument('--resamples', type=int, default=10000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output-dir', type=Path, default=ROOT/'bootstrap-results'/'matched-operating-points')
    args = p.parse_args()
    if args.resamples < 1: p.error('resamples must be positive')
    if args.output_dir.exists(): p.error('output directory already exists; choose a new one')
    def paths(spec, default=None):
        if spec is None: return default
        pairs = dict(spec)
        if len(spec) != 3 or set(pairs) != set(NAMES): p.error('Provide each of Original, FFT and LoRA exactly once')
        return {k: Path(v) for k, v in pairs.items()}
    test_paths = paths(args.test, DEFAULT_TEST)
    val_paths = paths(args.validation)
    tests = {name: read(path) for name, path in test_paths.items()}
    validate_alignment(tests)
    y = tests['Original'][1]
    vals = None
    if val_paths:
        vals = {name: read(path) for name,path in val_paths.items()}
        validate_alignment(vals)
        # Reject obvious test-as-validation mistakes.
        if vals['Original'][0] == tests['Original'][0] and np.array_equal(vals['Original'][1],y):
            raise ValueError('Validation predictions are the test set')
    curves = {name: pr_curve(y,tests[name][2]) for name in NAMES}
    orders = {name: score_order(tests[name][2]) for name in NAMES}
    thresholds = {name: best_threshold(vals[name][1],vals[name][2]) for name in NAMES} if vals else {}
    ap_draws = {name: np.empty(args.resamples) for name in NAMES}
    f1_draws = {name: np.empty(args.resamples) for name in NAMES} if vals else {}
    f1_point = {}
    if vals:
        for name in NAMES:
            pred = tests[name][2] >= thresholds[name][0]
            tp = int(((y == 1)&pred).sum()); fp = int(((y == 0)&pred).sum()); fn = int(((y == 1)&~pred).sum())
            f1_point[name] = float(2*tp/(2*tp+fp+fn)) if (2*tp+fp+fn) else None
    rng = np.random.default_rng(args.seed)
    n = len(y)
    print(f'Bootstrapping {args.resamples:,} paired samples of {n:,} rows', flush=True)
    for start in range(0,args.resamples,64):
        size = min(64,args.resamples-start)
        weights = rng.multinomial(n,np.full(n,1/n),size=size).astype(np.int32)
        for name in NAMES:
            order, ends = orders[name]
            ap_draws[name][start:start+size] = ap_from_weights(weights,y,order,ends)
            if vals:
                pred = tests[name][2] >= thresholds[name][0]
                tp = weights[:,(y == 1)&pred].sum(axis=1); fp = weights[:,(y == 0)&pred].sum(axis=1); fn = weights[:,(y == 1)&~pred].sum(axis=1)
                den = 2*tp+fp+fn
                f1_draws[name][start:start+size] = np.divide(2*tp,den,out=np.full(size,np.nan),where=den!=0)
        if (start//64)%20 == 0: print(f'Processed {start+size:,}/{args.resamples:,}',flush=True)
    output = {'method':'paired unstratified row percentile bootstrap', 'resamples':args.resamples,'seed':args.seed,'confidence_level':.95,
              'count':n,'positive_count':int(y.sum()),'score_column':'phishing_probability','positive_label':1,
              'inputs':{name:{'path':str(path),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()} for name,path in test_paths.items()},
              'validation_thresholds':{}, 'average_precision':{},'comparisons':{},
              'notes':['Bootstrap uses fixed models and thresholds; it does not capture training or threshold-selection uncertainty.', 'Row bootstrap assumes independent examples; repeated and related English examples may violate that assumption.', 'Intervals are unadjusted for multiple comparisons.', 'AP is the stepwise average precision, not trapezoidal PR-AUC.']}
    if vals:
        output['validation_inputs']={name:{'path':str(path),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()} for name,path in val_paths.items()}
        for name,(threshold,score) in thresholds.items(): output['validation_thresholds'][name]={'threshold':threshold,'validation_f1':score,'test_f1':f1_point[name],**interval(f1_draws[name])}
    else:
        output['validation_threshold_status']='Not computed: no validation prediction scores supplied. Test-set thresholds were not tuned.'
    for name in NAMES: output['average_precision'][name]={'estimate':curves[name][2], **interval(ap_draws[name])}
    for a,b in combinations(NAMES,2):
        comp={'average_precision':{'difference_b_minus_a':curves[b][2]-curves[a][2], **interval(ap_draws[b]-ap_draws[a])}}
        if vals: comp['f1']={'difference_b_minus_a':None if f1_point[a] is None or f1_point[b] is None else f1_point[b]-f1_point[a], **interval(f1_draws[b]-f1_draws[a])}
        output['comparisons'][a+' vs '+b]=comp
    args.output_dir.mkdir(parents=True)
    (args.output_dir/'results.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    fig,ax=plt.subplots(figsize=(8,7))
    for name,color in zip(NAMES,('#62748a','#c87532','#237a72')):
        rec,prec,ap=curves[name]; ci=output['average_precision'][name]['confidence_interval']
        caption=f'{name}: AP {ap:.4f}' + (f' [{ci[0]:.4f}, {ci[1]:.4f}]' if ci else ' [CI undefined]')
        ax.step(rec,prec,where='post',label=caption,color=color,lw=1.8)
    ax.axhline(y.mean(),color='gray',linestyle='--',label=f'Prevalence {y.mean():.4f}')
    ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Recall',ylabel='Precision',title='English test set: precision–recall curves')
    ax.legend(loc='lower left',fontsize=9); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(args.output_dir/'precision-recall.png',dpi=200); plt.close(fig)
    print('Saved',args.output_dir,flush=True)

if __name__=='__main__': main()

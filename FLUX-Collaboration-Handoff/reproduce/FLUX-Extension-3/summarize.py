"""Prompt-clustered holdout statistics, preserving the two paired seeds."""
import csv
import json
import math
from pathlib import Path
from statistics import mean,median
import sys
import numpy as np


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def lines(path):return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
def csv_write(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def clustered_interval(by_prompt,repetitions=100000):
    values=np.array([mean(by_prompt[k]) for k in sorted(by_prompt)],dtype=float)
    rng=np.random.default_rng(20261203)
    sampled=values[rng.integers(0,len(values),size=(repetitions,len(values)))].mean(axis=1)
    return np.quantile(sampled,[.025,.975]).tolist()


def main(output):
    plan=read(output/'plan.json');methods=plan['fresh_config_ids']
    expected={(s['prompt_id'],s['seed']) for s in plan['samples']}
    index={};per=[]
    for method in methods:
        q=output/'evaluation/quality'/('flux_ext1__'+method)
        clip=lines(q/'clip_scores.jsonl')
        if len(clip)!=80 or {(r['prompt_id'],r['seed']) for r in clip}!=expected:raise RuntimeError('CLIP pair coverage mismatch')
        clip={(r['prompt_id'],r['seed']):r['clip_score'] for r in clip}
        if method=='baseline28':lpips={k:dict(lpips=0.,ssim=1.) for k in expected}
        else:
            scored=lines(q/'lpips_scores__flux_ext1__baseline28.jsonl')
            if len(scored)!=80 or {(r['prompt_id'],r['seed']) for r in scored}!=expected:raise RuntimeError('LPIPS pair coverage mismatch')
            lpips={(r['prompt_id'],r['seed']):r for r in scored}
        for sample in plan['samples']:
            key=(sample['prompt_id'],sample['seed'])
            r=read(output/'images'/method/(sample['id']+'.json'))
            row=dict(method=method,prompt_id=key[0],category=sample['category'],seed=key[1],lpips=lpips[key]['lpips'],
                     clip_score=clip[key],ssim=lpips[key]['ssim'],seconds=r['seconds'],full_steps=r['full_steps'],
                     peak_allocated_gib=r['peak_allocated_gib'],timing_origin=r['timing_origin'])
            if not all(math.isfinite(row[k]) for k in ('lpips','clip_score','ssim','seconds')):raise RuntimeError('Nonfinite holdout metric')
            index[method,key]=row;per.append(row)
    summaries=[]
    for method in methods:
        rows=[r for r in per if r['method']==method]
        summaries.append(dict(method=method,count=80,mean_lpips=mean(r['lpips'] for r in rows),mean_clip_score=mean(r['clip_score'] for r in rows),
                              mean_ssim=mean(r['ssim'] for r in rows),median_seconds=median(r['seconds'] for r in rows),
                              median_paired_speedup=median(index['baseline28',(r['prompt_id'],r['seed'])]['seconds']/r['seconds'] for r in rows),
                              mean_full_steps=mean(r['full_steps'] for r in rows),max_peak_allocated_gib=max(r['peak_allocated_gib'] for r in rows)))
    pairs=[('damped04-r2-l025','tea04-r0'),('damped04-r2-l025','damped04-r1-l025'),
           ('tea04-r2','tea04-r0'),('damped04-r2-l025','tea04-r2'),('tea04-r0','eulerK')]
    comparisons=[];cases=[]
    for candidate,reference in pairs:
        groups={};deltas=[]
        for key in sorted(expected):
            a,b=index[candidate,key],index[reference,key]
            if a['full_steps']!=b['full_steps']:raise RuntimeError('Unequal complete-forward budgets')
            delta=a['lpips']-b['lpips'];groups.setdefault(key[0],[]).append(delta);deltas.append(delta)
            cases.append(dict(candidate=candidate,reference=reference,prompt_id=key[0],seed=key[1],delta_lpips=delta,candidate_lpips=a['lpips'],reference_lpips=b['lpips']))
        if len(groups)!=40 or any(len(v)!=2 for v in groups.values()):raise RuntimeError('Expected forty two-seed prompt clusters')
        ci=clustered_interval(groups)
        comparisons.append(dict(candidate=candidate,reference=reference,mean_delta_lpips=mean(deltas),ci95_prompt_cluster_low=ci[0],ci95_prompt_cluster_high=ci[1],
                                improved_images=sum(v < -1e-6 for v in deltas),worsened_images=sum(v > 1e-6 for v in deltas),
                                improved_prompt_means=sum(mean(v)<-1e-6 for v in groups.values()),images=80,prompt_clusters=40,
                                primary=(candidate,reference)==pairs[0]))
    analysis=output/'analysis';analysis.mkdir(exist_ok=True)
    csv_write(analysis/'summary.csv',summaries);csv_write(analysis/'per-image.csv',per)
    csv_write(analysis/'paired-comparisons.csv',comparisons);csv_write(analysis/'paired-cases.csv',cases)
    report=dict(summary=summaries,comparisons=comparisons,primary_comparison=comparisons[0],notes=[
        'Forty new hand-authored prompts in five categories, two fixed seeds each; no held-out tuning.',
        'Primary contrast was frozen: second order lambda0.25 minus direct reuse LPIPS; negative is better.',
        'Confidence intervals use 100000 percentile bootstrap resamples of forty prompt clusters, retaining both seeds.',
        'Other contrasts and CLIP/SSIM are secondary descriptive outcomes, without multiplicity-adjusted claims.',
        'LPIPS measures fidelity to 28-step no-cache output, not aesthetic or semantic correctness.',
        '80 dynamic TeaCache calibration runs define each matched budget/mask; their costs are separately recorded and excluded from formal speed.',
        'Fixed order0 images must match all eighty dynamic calibration images by RGB pixel hash.',
        'All six formal configurations are timed freshly with two warmups and rotated ordering. No millisecond speed claims.',
        'Matched-K Euler is a controlled comparator using known calibration budgets, not a standalone adaptive sampling algorithm.',
        'This is an independent prompt/seed check within the chosen task families, not an external benchmark or cross-model test.'
    ])
    (analysis/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('HOLDOUT_PRIMARY_RESULT',json.dumps(comparisons[0]),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))

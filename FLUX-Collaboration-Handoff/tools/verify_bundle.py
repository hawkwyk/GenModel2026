"""Verify the handoff's hashes, complete numerical records and published aggregate values."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    manifest=read(ROOT/'MANIFEST.json')
    for row in manifest['files']:
        path=(ROOT/row['path']).resolve()
        if not path.is_relative_to(ROOT):raise RuntimeError('Invalid manifest path')
        if not path.is_file() or path.stat().st_size!=row['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
            raise RuntimeError('Missing or changed file: '+row['path'])
    totals={}
    for phase in ('main-04','extension-1','extension-2','extension-3'):
        folder=ROOT/'results'/phase
        with gzip.open(folder/'generation-records.jsonl.gz','rt',encoding='utf-8') as f:records=[json.loads(line) for line in f if line.strip()]
        totals[phase]=len(records)
        table=csv_rows(folder/'analysis/per-image.csv');report=read(folder/'analysis/report.json')
        if phase=='main-04':
            assert len(table)==20
            for row in report['summaries']:
                if row['method']=='baseline_historical':continue
                key='lpips_order'+row['method'][0]
                assert abs(mean(float(r[key]) for r in table)-row['mean_lpips'])<1e-12
        else:
            for row in report['summary']:
                selected=[r for r in table if r['method']==row['method']]
                assert len(selected)==row['count']
                assert abs(mean(float(r['lpips']) for r in selected)-row['mean_lpips'])<1e-12
                assert abs(mean(float(r['full_steps']) for r in selected)-row['mean_full_steps'])<1e-12
    assert totals=={'main-04':80,'extension-1':240,'extension-2':160,'extension-3':480},totals
    holdout=ROOT/'results/extension-3'
    rows=csv_rows(holdout/'analysis/paired-cases.csv');report=read(holdout/'analysis/report.json')
    primary=report['primary_comparison']
    selected=[r for r in rows if r['candidate']==primary['candidate'] and r['reference']==primary['reference']]
    assert len(selected)==80 and len({r['prompt_id'] for r in selected})==40
    groups={}
    for r in selected:groups.setdefault(r['prompt_id'],[]).append(float(r['delta_lpips']))
    assert all(len(v)==2 for v in groups.values())
    assert abs(mean(mean(v) for v in groups.values())-primary['mean_delta_lpips'])<1e-12
    try:import numpy as np
    except ImportError:print('NUMPY_NOT_INSTALLED: cluster interval recomputation skipped; hashes and means passed.')
    else:
        values=np.array([mean(groups[k]) for k in sorted(groups)])
        rng=np.random.default_rng(20261203)
        ci=np.quantile(values[rng.integers(0,40,size=(100000,40))].mean(axis=1),[.025,.975])
        assert np.allclose(ci,[primary['ci95_prompt_cluster_low'],primary['ci95_prompt_cluster_high']],rtol=0,atol=1e-12)
        print('PROMPT_CLUSTER_CI_OK',ci.tolist())
    print('HANDOFF_VERIFIED',len(manifest['files']),'files; saved generation rows',totals)
    print('820 new formal renders; counts above include reused references and must not be summed as independent data.')


if __name__=='__main__':main()

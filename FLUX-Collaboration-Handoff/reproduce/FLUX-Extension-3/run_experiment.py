"""Frozen 40-prompt, two-seed holdout. No tuning and no oracle forwards."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import ext1
from predictor import make_predictor

HERE=Path(__file__).resolve().parent
read,write,sha=ext1.read,ext1.write,ext1.sha
BASE_CHECK=ext1.check_trace


def pixel_hash(image):
    return hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()


def check_trace(record,config):
    if config.get('dynamic'):
        mask=record['full_step_indices']
        if not mask or mask!=sorted(set(mask)) or mask[0]!=0 or mask[-1]!=27:
            raise RuntimeError('Invalid dynamic TeaCache refresh mask')
        config=dict(config,full_step_indices=mask)
    BASE_CHECK(record,config)


def configuration(plan,method,pilot=None):
    allowed=set(plan['fresh_config_ids'])|{'pilot04'}
    if method not in allowed:raise ValueError(method)
    config=dict(method=method,steps=28,order=None,threshold=None,timesteps=plan['timesteps'],
                full_step_indices=list(range(28)),strength=1.)
    if method=='pilot04':
        config.update(order=0,threshold=.4,full_step_indices=None,dynamic=True)
    elif method=='eulerK':
        k=len(pilot['full_step_indices'])
        config.update(steps=k,timesteps=None,full_step_indices=list(range(k)))
    elif method!='baseline28':
        order=0 if method=='tea04-r0' else 1 if method=='damped04-r1-l025' else 2
        config.update(order=order,threshold=.4,full_step_indices=pilot['full_step_indices'],
                      strength=.25 if method.startswith('damped') else 1.)
    return config


def status(project,output,records,phase,pilots=0):
    write(output/'progress.json',dict(phase=phase,completed=len(records),total=480,pilots_completed=pilots,pilots_total=80,
                                    updated_at=datetime.now(timezone.utc).isoformat()))
    (project/'extension-3.status').write_text(phase+'\n',encoding='utf-8')


def prepare(project,model,plan):
    runner=ext1.Generator(project,model,plan)
    Predictor=make_predictor(runner.replay_module.ResidualReplay)
    runner.strength=1.
    runner.replay_module.ResidualReplay=lambda ts,mask,order:Predictor(ts,mask,order,runner.strength)
    ext1.check_trace=check_trace
    return runner


def smoke(runner,project,output,source,signature):
    from PIL import Image
    path=output/'validation.json';checks=read(path) if path.exists() else {}
    for prompt_id in source['validation_prompt_ids']:
        sample=next(s for s in source['samples'] if s['id']==prompt_id)
        for order,strength,parent,method in [(2,0.,'extension-1','tea04-r0'),(2,1.,'extension-1','tea04-r2'),
                                           (1,.25,'extension-2','damped04-r1-l025'),(2,.25,'extension-2','damped04-r2-l025')]:
            key=f'{prompt_id}-p{order}-l{strength}'
            reference=project/parent/'images'/method/(prompt_id+'.png')
            if key in checks:
                if checks[key]['signature']!=signature or checks[key]['reference_sha256']!=sha(reference):
                    raise RuntimeError('Saved validation differs from the previous experiment')
                continue
            runner.strength=strength
            image,row=runner.generate(sample,ext1.spec(source,'tea04-r'+str(order),sample))
            with Image.open(reference) as expected:
                if image.size!=expected.size or image.convert('RGB').tobytes()!=expected.convert('RGB').tobytes():
                    raise RuntimeError('Original image consistency failed: '+key)
            checks[key]=dict(signature=signature,pixel_equal=True,reference_sha256=sha(reference),full_step_indices=row['full_step_indices'])
            write(path,checks);print('VALIDATION_OK',key,flush=True)
    print('HOLDOUT_SMOKE_PASSED: all 12 earlier-image consistency checks',flush=True)


def collect_pilots(runner,project,output,plan,signature):
    pilots={};warmed=False
    for sample in plan['samples']:
        path=output/'pilot04'/(sample['id']+'.json')
        if path.exists():
            row=read(path)
            if row['signature']!=signature or row['prompt']!=sample['prompt'] or row['seed']!=sample['seed']:
                raise RuntimeError('Pilot belongs to a different held-out case')
            check_trace(row,configuration(plan,'pilot04'))
        else:
            config=configuration(plan,'pilot04');runner.strength=1.
            if not warmed:
                for i in range(plan['warmups']):runner.generate(dict(sample,seed=4242+i),config,dynamic=True)
                warmed=True
            image,row=runner.generate(sample,config,dynamic=True)
            row.update(signature=signature,prompt=sample['prompt'],seed=sample['seed'],pixel_sha256=pixel_hash(image),
                       prompt_id=sample['prompt_id'],case_id=sample['id'],role='schedule calibration; excluded from formal speed')
            write(path,row)
            print(f"PILOT_OK {len(pilots)+1}/80 {sample['id']} full={row['full_steps']}",flush=True)
        pilots[sample['id']]=row
        status(project,output,{},'COLLECTING_SCHEDULES',len(pilots))
    return pilots


def generate(runner,project,output,plan,pilots,signature):
    records={}
    for method in plan['fresh_config_ids']:
        for sample in plan['samples']:
            row=ext1.valid_saved(output,method,sample,configuration(plan,method,pilots[sample['id']]),signature)
            if row is not None:records[method,sample['id']]=row
    warmed=set();cohort=datetime.now(timezone.utc).isoformat();methods=plan['fresh_config_ids']
    for index,sample in enumerate(plan['samples']):
        rotated=methods[index%len(methods):]+methods[:index%len(methods)]
        for method in rotated:
            if (method,sample['id']) in records:continue
            config=configuration(plan,method,pilots[sample['id']]);runner.strength=config['strength']
            if method not in warmed:
                for i in range(plan['warmups']):runner.generate(dict(sample,seed=4242+i),config)
                warmed.add(method)
            image,row=runner.generate(sample,config)
            if method=='tea04-r0' and pixel_hash(image)!=pilots[sample['id']]['pixel_sha256']:
                raise RuntimeError('Fixed order 0 differs from original dynamic TeaCache: '+sample['id'])
            row.update(strength=config['strength'],group_id=sample['prompt_id'],dynamic_pilot_pixel_equal=True if method=='tea04-r0' else None)
            row=ext1.save_image(output,method,sample,image,row,signature,cohort)
            records[method,sample['id']]=row
            status(project,output,records,'GENERATING',80)
            print(f"IMAGE_OK {len(records)}/480 {method}/{sample['id']} {row['seconds']:.3f}s full={row['full_steps']}",flush=True)
    if len(records)!=480:raise RuntimeError('Incomplete held-out matrix')
    return records


def export(output,plan,records):
    rows=[]
    for method in plan['fresh_config_ids']:
        for sample in plan['samples']:
            r=records[method,sample['id']]
            rows.append(dict(config_id='flux_ext1__'+method,prompt_id=sample['prompt_id'],seed=sample['seed'],repetition=0,
                             status='ok',scheduler='flowmatch_euler',steps=r['inference_steps'],
                             cache_method='none' if method in ('baseline28','eulerK') else 'fixed_residual',
                             prompt=sample['prompt'],image_path=f"../images/{method}/{sample['id']}.png",
                             latency_seconds=r['seconds'],peak_vram_bytes=int(r['peak_allocated_gib']*2**30),
                             full_transformer_calls=r['full_steps'],timing_origin=r['timing_origin']))
    evaluation=output/'evaluation';evaluation.mkdir(exist_ok=True)
    (evaluation/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True)
    args=parser.parse_args();project=args.project.resolve();output=project/'extension-3';output.mkdir(exist_ok=True)
    plan=read(HERE/'plan.json');source=read(HERE/'source-plan.json');signature=sha(HERE/'SHA256SUMS')
    selection=read(project/'extension-2/analysis/selection.json')
    if selection['selected_damped_method']!='damped04-r2-l025':raise RuntimeError('Frozen selection differs from development result')
    if (output/'plan.json').exists() and read(output/'plan.json')!=plan:raise RuntimeError('Held-out plan changed')
    write(output/'plan.json',plan)
    model=Path('/.autodl-model/data/black-forest-labs/FLUX.1-dev')
    ext1.preflight(project,output,model,source,signature)
    status(project,output,{},'VALIDATING');runner=prepare(project,model,plan)
    try:
        smoke(runner,project,output,source,signature)
        pilots=collect_pilots(runner,project,output,plan,signature)
        records=generate(runner,project,output,plan,pilots,signature)
    finally:runner.close()
    export(output,plan,records);status(project,output,records,'SCORING',80)
    ext1.score(project,output,plan)
    import summarize
    summarize.main(output)
    status(project,output,records,'SCORED',80)


if __name__=='__main__':main()

"""CPU integrity tests for the frozen holdout and prompt/seed pairing."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import run_experiment as ex
import summarize

HERE=Path(__file__).resolve().parent


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.plan=ex.read(HERE/'plan.json')
        self.mask=[0,2,5,8,11,14,16,18,20,22,24,26,27]

    def test_frozen_new_prompt_seed_matrix(self):
        samples=self.plan['samples']
        self.assertEqual(len(samples),80)
        self.assertEqual(len({s['id'] for s in samples}),80)
        self.assertEqual(len({s['prompt_id'] for s in samples}),40)
        self.assertEqual({s['seed'] for s in samples},{2026,2027})
        source=ex.read(HERE/'source-plan.json')
        self.assertFalse({s['prompt'] for s in samples}&{s['prompt'] for s in source['samples']})
        self.assertEqual(len(samples)*len(self.plan['fresh_config_ids']),480)

    def test_equal_budget_and_selected_strength(self):
        for method in self.plan['fresh_config_ids']:
            config=ex.configuration(self.plan,method,dict(full_step_indices=self.mask))
            if method=='baseline28':self.assertEqual(len(config['full_step_indices']),28)
            else:self.assertEqual(len(config['full_step_indices']),13)
            if method.startswith('damped'):self.assertEqual(config['strength'],.25)
            if method=='eulerK':self.assertEqual(config['steps'],13)

    def test_dynamic_trace_validation_rejects_bad_mask(self):
        config=ex.configuration(self.plan,'pilot04')
        row=dict(full_steps=13,full_step_indices=self.mask,timesteps=self.plan['timesteps'])
        ex.check_trace(row,config)
        for bad in ([0,2,2,27],[0,5,26],[1,5,27]):
            with self.assertRaises(RuntimeError):ex.check_trace(dict(row,full_step_indices=bad),config)

    def test_export_and_seed_aware_cluster_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);ex.write(root/'plan.json',self.plan);records={}
            for method in self.plan['fresh_config_ids']:
                quality=root/'evaluation/quality'/('flux_ext1__'+method);quality.mkdir(parents=True)
                clips=[];scores=[]
                for sample in self.plan['samples']:
                    cfg=ex.configuration(self.plan,method,dict(full_step_indices=self.mask))
                    row=dict(seconds=17. if method=='baseline28' else 8.,full_steps=len(cfg['full_step_indices']),
                             inference_steps=cfg['steps'],peak_allocated_gib=34.,timing_origin='test')
                    records[method,sample['id']]=row
                    ex.write(root/'images'/method/(sample['id']+'.json'),row)
                    clips.append(dict(prompt_id=sample['prompt_id'],seed=sample['seed'],clip_score=.35))
                    value={'baseline28':0.,'eulerK':.37,'tea04-r0':.25,'tea04-r2':.316,'damped04-r1-l025':.248}.get(method)
                    if method=='damped04-r2-l025':value=.23 if sample['seed']==2026 else .26
                    scores.append(dict(prompt_id=sample['prompt_id'],seed=sample['seed'],lpips=value,ssim=.8))
                (quality/'clip_scores.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in clips))
                if method!='baseline28':(quality/'lpips_scores__flux_ext1__baseline28.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in scores))
            ex.export(root,self.plan,records)
            exported=summarize.lines(root/'evaluation/metrics.jsonl')
            self.assertEqual(len(exported),480)
            self.assertEqual(len({(r['config_id'],r['prompt_id'],r['seed']) for r in exported}),480)
            with contextlib.redirect_stdout(io.StringIO()):summarize.main(root)
            report=ex.read(root/'analysis/report.json');primary=report['primary_comparison']
            self.assertEqual(len(report['summary']),6)
            self.assertEqual(primary['prompt_clusters'],40)
            self.assertEqual(primary['improved_images'],40)
            self.assertEqual(primary['worsened_images'],40)
            self.assertEqual(primary['improved_prompt_means'],40)
            self.assertAlmostEqual(primary['mean_delta_lpips'],-.005,places=12)
            self.assertAlmostEqual(primary['ci95_prompt_cluster_low'],-.005,places=12)
            self.assertAlmostEqual(primary['ci95_prompt_cluster_high'],-.005,places=12)
            target=root/'evaluation/quality/flux_ext1__tea04-r0/clip_scores.jsonl'
            lines=target.read_text().splitlines();lines[-1]=lines[0];target.write_text('\n'.join(lines)+'\n')
            with self.assertRaises(RuntimeError):summarize.main(root)


if __name__=='__main__':unittest.main()

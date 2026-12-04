"""CPU tests for damping algebra and passive diagnostic instrumentation."""
import importlib.util
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

import diagnose
import ext1
from predictor import make_predictor
from run_experiment import configuration
import summarize

HERE = Path(__file__).resolve().parent


def original_class():
    module = importlib.util.spec_from_file_location("tested_replay", HERE / "original-replay-for-tests.py")
    imported = importlib.util.module_from_spec(module)
    module.loader.exec_module(imported)
    return imported.ResidualReplay


class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.Base = original_class()
        self.Predictor = make_predictor(self.Base)

    def fill(self, controller):
        for t in controller.timesteps[:3]:
            controller.next_step()
            value = torch.tensor([t * t + 2*t + 1, 2*t*t-t+3], dtype=torch.float32)
            controller.record(value)
        controller.next_step()

    def test_endpoints_are_exact_even_for_bf16(self):
        for degree in (1, 2):
            original = self.Base([10., 8., 5., 2., 0.], [0, 1, 2, 4], degree)
            full = self.Predictor([10., 8., 5., 2., 0.], [0, 1, 2, 4], degree, 1.)
            zero = self.Predictor([10., 8., 5., 2., 0.], [0, 1, 2, 4], degree, 0.)
            for control in (original, full, zero):
                self.fill(control)
                control.history = type(control.history)([(t, r.to(torch.bfloat16)) for t,r in control.history], maxlen=control.history.maxlen)
            self.assertTrue(torch.equal(original.predict(), full.predict()))
            self.assertTrue(torch.equal(zero.predict(), zero.history[-1][1]))

    def test_nonuniform_quadratic_and_entire_correction(self):
        original = self.Base([10., 8., 5., 2., 0.], [0, 1, 2, 4], 2)
        damped = self.Predictor([10., 8., 5., 2., 0.], [0, 1, 2, 4], 2, .25)
        for control in (original, damped):
            self.fill(control)
        raw = original.predict()
        self.assertTrue(torch.allclose(raw, torch.tensor([9.,9.]), atol=1e-5))
        expected = damped.history[-1][1] + .25*(raw-damped.history[-1][1])
        self.assertTrue(torch.equal(damped.predict(), expected))
        self.assertEqual(len(damped.history), 3)

    def test_history_fallback_and_invalid_strength(self):
        control=self.Predictor([10., 8., 5., 2., 0.], [0, 2, 4], 2, .5)
        control.next_step();control.record(torch.tensor([1.,2.],dtype=torch.bfloat16));control.next_step()
        self.assertTrue(torch.equal(control.predict(),control.history[-1][1]))
        self.assertEqual(control.effective_orders,[1,0,0])
        with self.assertRaises(ValueError):
            self.Predictor([10.,0.],[0,1],2,float('nan'))

    def test_matrix_budgets(self):
        plan=ext1.read(HERE/'plan.json')
        self.assertEqual(len(plan['fresh_config_ids'])*len(plan['samples']),80)
        for sample in plan['samples']:
            for method in plan['fresh_config_ids']:
                config=configuration(plan,method,sample)
                expected=plan['schedules'][sample['id']]['0.4']
                self.assertEqual(config['full_step_indices'],expected['full_step_indices'])
                self.assertEqual(config['timesteps'],expected['timesteps'])
                self.assertIn(config['strength'],(.25,.5))


class Affine(nn.Module):
    def __init__(self, scale, bias):
        super().__init__();self.scale=scale;self.bias=bias

    def forward(self, x):
        return x*self.scale+self.bias


class FakeTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.x_embedder=nn.Linear(2,2,bias=False)
        with torch.no_grad():self.x_embedder.weight.copy_(torch.eye(2))
        self.transformer_blocks=nn.ModuleList([Affine(1.02,.01)])
        self.single_transformer_blocks=nn.ModuleList([Affine(1.01,-.005)])

    def trunk(self, x):
        x=self.transformer_blocks[0](x)
        text=torch.zeros((1,1,2))
        return self.single_transformer_blocks[-1](torch.cat([text,x],dim=1))[:,1:,:]

    def forward(self, hidden_states, **kwargs):
        return self.trunk(self.x_embedder(hidden_states))

    def cached(self, hidden_states, **kwargs):
        control=self.residual_replay
        complete=control.next_step()
        x=self.x_embedder(hidden_states)
        if complete:
            result=self.trunk(x)
            control.record((result-x).detach())
            return result
        return x+control.predict()


class FakePipe:
    def __init__(self, timesteps):
        self.transformer=FakeTransformer()
        self.scheduler=SimpleNamespace(timesteps=torch.tensor(timesteps))

    def __call__(self, prompt, num_inference_steps, callback_on_step_end, **kwargs):
        latent=torch.tensor([[[.4,.9],[.2,-.3]]])
        with torch.no_grad():
            for i in range(num_inference_steps):
                result=self.transformer(hidden_states=latent)
                latent=latent-.03*result
                callback_on_step_end(self,i,self.scheduler.timesteps[i],{})
        return SimpleNamespace(images=[latent.clone()])


class DiagnosticTests(unittest.TestCase):
    def test_observation_preserves_output_and_never_updates_shadow_history(self):
        plan=ext1.read(HERE/'plan.json')
        sample=plan['samples'][0]
        times=plan['schedules'][sample['id']]['0.4']['timesteps']
        pipe=FakePipe(times)
        runner=SimpleNamespace(torch=torch,pipe=pipe,original_forward=pipe.transformer.forward,
                               fixed_forward=pipe.transformer.cached,Predictor=make_predictor(original_class()))
        with patch.object(torch.cuda,'synchronize',lambda:None):
            image,teacher,inputs=diagnose.trace(runner,sample,plan)
            pipe.transformer.forward=runner.original_forward
            expected=pipe(sample['prompt'],num_inference_steps=28,callback_on_step_end=lambda p,i,t,k:k).images[0]
            self.assertTrue(torch.equal(image,expected))
            for threshold in (.4,.8):
                for degree in (0,1,2):
                    image,data,_=diagnose.trace(runner,sample,plan,inputs,threshold,degree)
                    key='0.4' if threshold==.4 else '0.8'
                    schedule=plan['schedules'][sample['id']][key]
                    pipe.transformer.residual_replay=runner.Predictor(times,schedule['full_step_indices'],degree,1.)
                    pipe.transformer.forward=runner.fixed_forward
                    expected=pipe(sample['prompt'],num_inference_steps=28,callback_on_step_end=lambda p,i,t,k:k).images[0]
                    self.assertTrue(torch.equal(image,expected))
                    self.assertEqual(data['oracle_full_step_indices'],list(range(28)))
                    self.assertEqual(data['full_step_indices'],schedule['full_step_indices'])
                    self.assertEqual(len(data['errors']),28-len(schedule['full_step_indices']))
                    self.assertTrue(data['oracle_never_updates_history'])
            self.assertEqual(len(teacher['errors']),sum(28-len(plan['schedules'][sample['id']][s]['full_step_indices']) for s in ('0.4','0.8'))*3)


class SummaryTests(unittest.TestCase):
    def test_paired_summary_and_development_selection(self):
        plan=ext1.read(HERE/'plan.json')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            ext1.write(root/'plan.json',plan)
            methods=plan['fresh_config_ids']+plan['reused_config_ids']
            for mi,method in enumerate(methods):
                for sample in plan['samples']:
                    config=configuration(plan,method,sample)
                    ext1.write(root/'images'/method/(sample['id']+'.json'),dict(full_steps=len(config['full_step_indices']),seconds=8.,strength=config['strength'],timing_origin='test'))
                quality=root/'evaluation/quality'/('flux_ext1__'+method)
                quality.mkdir(parents=True)
                clip=[dict(prompt_id=s['id'],seed=s['seed'],clip_score=.35) for s in plan['samples']]
                (quality/'clip_scores.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in clip))
                if method!='baseline28':
                    values=[.24,.27,.30,.31,0.,.25,.28,.32]
                    scores=[dict(prompt_id=s['id'],seed=s['seed'],lpips=values[mi],ssim=.8) for s in plan['samples']]
                    (quality/'lpips_scores__flux_ext1__baseline28.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in scores))
            for prompt_id in plan['diagnostic_prompt_ids']:
                for method in ['teacher']+[f'tea{level}-r{order}' for level in ('04','08') for order in (0,1,2)]:
                    teacher=method=='teacher'
                    pairs=[(level,order) for level in (.4,.8) for order in (0,1,2)] if teacher else [(.4 if method.startswith('tea04') else .8,int(method[-1]))]
                    errors=[dict(trajectory='teacher' if teacher else 'own',threshold=level,order=order,prediction_nrmse=.1,reuse_nrmse=.2,correction_over_true_rms=.1,prediction_cosine=.9,lagrange_amplification=2.) for level,order in pairs]
                    data=dict(prompt_id=prompt_id,seed=42,trajectory='teacher' if teacher else 'own',threshold=None if teacher else pairs[0][0],order=None if teacher else pairs[0][1],pixel_equal_formal=True,oracle_never_updates_history=True,errors=errors,latent_trajectory=[dict(step_index=0,latent_drift_nrmse=0.)])
                    ext1.write(root/'diagnostics'/(prompt_id+'__'+method+'.json'),data)
            with contextlib.redirect_stdout(io.StringIO()):
                summarize.main(root)
            report=ext1.read(root/'analysis/report.json')
            self.assertEqual(len(report['summary']),8)
            self.assertEqual(len(report['comparisons']),8)
            self.assertEqual(len(report['diagnostics']),36)
            self.assertEqual(report['selection']['selected_damped_method'],plan['fresh_config_ids'][0])
            self.assertTrue(report['selection']['beats_reuse_on_development_mean'])


if __name__=='__main__':
    unittest.main()

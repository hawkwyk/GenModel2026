"""Passive diagnostics: teacher history versus the method's own trajectory.

Oracle complete forwards are diagnostic only. They never update prediction history.
Final diagnostic images must exactly match the already completed formal images.
"""
import math
from pathlib import Path
from time import perf_counter

import ext1
from predictor import lagrange_amplification


def tensor_rms(torch, value):
    return value.float().square().mean().sqrt()


def error_row(torch, controller, target, prediction, step, threshold, trajectory):
    target32, prediction32, reused32 = target.float(), prediction.float(), controller.history[-1][1].float()
    scale = target32.square().mean().sqrt().clamp_min(1e-12)
    prediction_scale = prediction32.square().mean().sqrt().clamp_min(1e-12)
    values = torch.stack([
        scale,
        (prediction32 - target32).square().mean().sqrt() / scale,
        (reused32 - target32).square().mean().sqrt() / scale,
        (prediction32 - reused32).square().mean().sqrt() / scale,
        (prediction32 * target32).mean() / (scale * prediction_scale),
    ]).double().cpu().tolist()
    if not all(math.isfinite(v) for v in values):
        raise RuntimeError("Nonfinite residual diagnostic; inspect before interpreting it")
    times = controller.timesteps
    last_t = controller.history[-1][0]
    last_step = times.index(last_t)
    row = dict(trajectory=trajectory, threshold=threshold, order=controller.order,
               effective_order=len(controller.history) - 1, step_index=step, timestep=times[step],
               phase="early" if step < 9 else "middle" if step < 18 else "late",
               last_full_step=last_step, lag_steps=step - last_step, lag_timestep=abs(times[step] - last_t),
               lagrange_amplification=lagrange_amplification(controller.history, times[step]),
               true_residual_rms=values[0], prediction_nrmse=values[1], reuse_nrmse=values[2],
               correction_over_true_rms=values[3], prediction_cosine=values[4])
    return row


def trace(runner, sample, plan, teacher_inputs=None, threshold=None, order=None):
    torch, pipe = runner.torch, runner.pipe
    transformer = pipe.transformer
    transformer.previous_residual = None
    transformer.previous_modulated_input = None
    transformer.residual_replay = None
    teacher = teacher_inputs is None
    captured = dict(active=False, initial=None, residual=None)
    state = dict(step=0, tag=None)
    events, errors, trajectory, observed_inputs = [], [], [], []
    if teacher:
        controls = []
        for level in ("0.4", "0.8"):
            schedule = plan["schedules"][sample["id"]][level]
            for degree in (0, 1, 2):
                controls.append((float(level), runner.Predictor(schedule["timesteps"], schedule["full_step_indices"], degree, 1.)))
        config = ext1.spec(plan, "baseline28", sample)
        controller = None
    else:
        method = ("tea04" if threshold == .4 else "tea08") + "-r" + str(order)
        config = ext1.spec(plan, method, sample)
        controller = runner.Predictor(config["timesteps"], config["full_step_indices"], order, 1.)
        transformer.residual_replay = controller
        transformer.enable_teacache = True

    def capture_initial(_module, _inputs, output):
        if captured["active"]:
            captured["initial"] = output.detach().clone()

    def capture_residual(_module, _inputs, output):
        if captured["active"]:
            if not isinstance(output, torch.Tensor) or captured["initial"] is None:
                raise RuntimeError("Unexpected FLUX block output for diagnostic hooks")
            n = captured["initial"].shape[1]
            captured["residual"] = (output[:, -n:, :] - captured["initial"]).detach()

    def count_full(*_):
        events.append((state["tag"], state["step"]))

    def oracle(args, kwargs):
        captured.update(active=True, initial=None, residual=None)
        try:
            result = runner.original_forward(*args, **kwargs)
        finally:
            captured["active"] = False
        if captured["residual"] is None:
            raise RuntimeError("A complete forward did not produce a captured residual")
        return result, captured["residual"]

    def wrapped(*args, **kwargs):
        step = state["step"]
        latent = kwargs.get("hidden_states")
        if latent is None:
            latent = args[0]
        if teacher:
            observed_inputs.append(latent.detach().cpu().clone())
            state["tag"] = "teacher_full"
            result, target = oracle(args, kwargs)
            for level, control in controls:
                complete = control.next_step()
                if complete:
                    control.record(target)
                else:
                    errors.append(error_row(torch, control, target, control.predict(), step, level, "teacher"))
            trajectory.append(dict(step_index=step, latent_drift_nrmse=0.))
            return result
        baseline_input = teacher_inputs[step].to(device=latent.device)
        drift = float((tensor_rms(torch, latent.float() - baseline_input.float()) / tensor_rms(torch, baseline_input).clamp_min(1e-12)).cpu())
        snapshot = (controller.position, tuple((t, id(r)) for t, r in controller.history), tuple(controller.effective_orders))
        state["tag"] = "oracle_shadow"
        _, target = oracle(args, kwargs)
        after = (controller.position, tuple((t, id(r)) for t, r in controller.history), tuple(controller.effective_orders))
        if snapshot != after:
            raise RuntimeError("Oracle residual leaked into the prediction controller")
        state["tag"] = "method_full"
        result = runner.fixed_forward(*args, **kwargs)
        complete = step in controller.full_indices
        if complete:
            if not torch.equal(target, controller.history[-1][1]):
                raise RuntimeError("Captured original-forward residual differs from TeaCache's true residual")
        else:
            row = error_row(torch, controller, target, controller.last_prediction, step, threshold, "own")
            row["latent_drift_nrmse"] = drift
            errors.append(row)
        trajectory.append(dict(step_index=step, latent_drift_nrmse=drift, complete=complete))
        return result

    def finish(_pipe, index, _timestep, kwargs):
        state["step"] = index + 1
        return kwargs

    handles = [transformer.x_embedder.register_forward_hook(capture_initial),
               transformer.single_transformer_blocks[-1].register_forward_hook(capture_residual),
               transformer.transformer_blocks[0].register_forward_pre_hook(count_full)]
    transformer.forward = wrapped
    try:
        torch.cuda.synchronize()
        start = perf_counter()
        image = pipe(sample["prompt"], height=plan["size"], width=plan["size"],
                     num_inference_steps=plan["steps"], guidance_scale=plan["guidance"],
                     generator=torch.Generator("cpu").manual_seed(sample["seed"]), callback_on_step_end=finish).images[0]
        torch.cuda.synchronize()
        diagnostic_seconds = perf_counter() - start
    finally:
        for handle in handles:
            handle.remove()
        transformer.forward = runner.original_forward
        transformer.residual_replay = None
    if state["step"] != 28 or pipe.scheduler.timesteps.tolist() != plan["schedules"][sample["id"]]["0.4"]["timesteps"]:
        raise RuntimeError("Diagnostic scheduler trajectory differs from the registered trajectory")
    actual = [i for tag, i in events if tag == ("teacher_full" if teacher else "method_full")]
    shadow = [i for tag, i in events if tag == "oracle_shadow"]
    if actual != config["full_step_indices"] or (not teacher and shadow != list(range(28))):
        raise RuntimeError("Diagnostic full-forward trace is inconsistent")
    metadata = dict(prompt_id=sample["id"], seed=sample["seed"], trajectory="teacher" if teacher else "own",
                    threshold=threshold, order=order, full_step_indices=actual, oracle_full_step_indices=shadow,
                    diagnostic_seconds=diagnostic_seconds, oracle_never_updates_history=True,
                    errors=errors, latent_trajectory=trajectory)
    return image, metadata, observed_inputs


def run_diagnostics(runner, project, output, plan, signature):
    directory = output / "diagnostics"
    directory.mkdir(exist_ok=True)

    def exists(name, reference):
        stem = directory / name
        if not stem.with_suffix(".json").is_file():
            return False
        row = ext1.read(stem.with_suffix(".json"))
        if row["signature"] != signature or ext1.sha(stem.with_suffix(".png")) != row["image_sha256"] or not ext1.image_equal(stem.with_suffix(".png"), reference):
            raise RuntimeError("Saved diagnostic image is inconsistent")
        return True

    def save(name, image, metadata, reference):
        stem = directory / name
        image.save(stem.with_suffix(".png"))
        if not ext1.image_equal(stem.with_suffix(".png"), reference):
            raise RuntimeError(f"Diagnostic observation changed the generated image: {name}")
        metadata.update(signature=signature, image_sha256=ext1.sha(stem.with_suffix(".png")), pixel_equal_formal=True)
        ext1.write(stem.with_suffix(".json"), metadata)
        print("DIAGNOSTIC_OK", name, f"{metadata['diagnostic_seconds']:.1f}s (excluded from acceleration timing)", flush=True)

    for prompt_id in plan["diagnostic_prompt_ids"]:
        sample = next(s for s in plan["samples"] if s["id"] == prompt_id)
        teacher_name = prompt_id + "__teacher"
        baseline = project / "extension-1/images/baseline28" / (prompt_id + ".png")
        pending = []
        for threshold in (.4, .8):
            for order in (0, 1, 2):
                method = ("tea04" if threshold == .4 else "tea08") + "-r" + str(order)
                name = prompt_id + "__" + method
                reference = project / "extension-1/images" / method / (prompt_id + ".png")
                if not exists(name, reference):
                    pending.append((threshold, order, name, reference))
        if not pending and exists(teacher_name, baseline):
            print("DIAGNOSTIC_RESUMED", prompt_id, flush=True)
            continue
        image, metadata, teacher_inputs = trace(runner, sample, plan)
        save(teacher_name, image, metadata, baseline)
        for threshold, order, name, reference in pending:
            image, metadata, _ = trace(runner, sample, plan, teacher_inputs, threshold, order)
            save(name, image, metadata, reference)
        del teacher_inputs
    count = len(plan["diagnostic_prompt_ids"])
    print(f"DIAGNOSTICS_COMPLETE: {count} teacher and {6*count} own-trajectory traces, all final images match formal runs", flush=True)

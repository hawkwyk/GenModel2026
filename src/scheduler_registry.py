from typing import Any

from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    StableDiffusionPipeline,
    UniPCMultistepScheduler,
)

SCHEDULER_CLASSES = {
    "DDIMScheduler": DDIMScheduler,
    "DPMSolverMultistepScheduler": DPMSolverMultistepScheduler,
    "UniPCMultistepScheduler": UniPCMultistepScheduler,
}


def create_scheduler(
    pipe: StableDiffusionPipeline, config: dict[str, Any]
):
    class_name = config["class"]
    try:
        scheduler_class = SCHEDULER_CLASSES[class_name]
    except KeyError as error:
        raise ValueError(f"Unsupported scheduler: {class_name}") from error
    return scheduler_class.from_config(pipe.scheduler.config, **config.get("kwargs", {}))

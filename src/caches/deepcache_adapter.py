from typing import Any

from DeepCache import DeepCacheSDHelper
from diffusers import StableDiffusionPipeline


class CacheAdapter:
    def __init__(self, pipe: StableDiffusionPipeline):
        self.pipe = pipe
        self.helper = DeepCacheSDHelper(pipe)
        self._official_is_skip_step = self.helper.is_skip_step
        self.enabled = False
        self.config: dict[str, Any] = {"name": "none", "method": "none"}

    def configure(self, config: dict[str, Any]) -> None:
        if self.enabled:
            self.helper.disable()
            self.enabled = False
        self.config = config
        if config["method"] == "none":
            return
        if config["method"] != "deepcache":
            raise ValueError(f"Unsupported SD 1.5 cache: {config['method']}")
        self.helper.set_params(
            cache_interval=int(config["cache_interval"]),
            cache_branch_id=int(config["cache_branch_id"]),
            skip_mode=config.get("skip_mode", "uniform"),
        )
        self.helper.enable()
        start = int(config.get("cache_start_step", 0))
        end = config.get("cache_end_step")

        def gated_is_skip_step(block_i, layer_i, blocktype="down"):
            step = self.helper.cur_timestep
            if step < start or (end is not None and step >= int(end)):
                return False
            return self._official_is_skip_step(block_i, layer_i, blocktype)

        self.helper.is_skip_step = gated_is_skip_step
        self.enabled = True

    def reset(self) -> None:
        if not self.enabled:
            return
        self.helper.cur_timestep = 0
        self.helper.cached_output = {}
        self.helper.start_timestep = None

    def close(self) -> None:
        if self.enabled:
            self.helper.disable()
            self.enabled = False

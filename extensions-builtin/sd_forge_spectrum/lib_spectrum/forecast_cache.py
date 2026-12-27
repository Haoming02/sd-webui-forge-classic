# https://github.com/Comfy-Org/ComfyUI/pull/18626

import math
from collections import Counter
from functools import partial, wraps
from unittest.mock import patch

import torch

from backend.sampling.condition import ConditionConstant
from lib_spectrum import logger


class ForecastKey(ConditionConstant):

    def can_concat(self, other):
        return True

    def concat(self, others):
        return [self.cond, *(other.cond for other in others)]


class ForecastCache:
    def __init__(self, reuse_threshold: float, start_percent: float, end_percent: float, max_skip: int):
        self.reuse_threshold = reuse_threshold
        self.start_percent = start_percent
        self.end_percent = end_percent
        self.max_skip = max_skip

    def patch(self, sampler):
        original = sampler.launch_sampling

        @wraps(original)
        def launch_sampling(steps, func):
            sampler.launch_sampling = original
            unet = sampler.p.sd_model.forge_objects.unet
            options = unet.model_options
            sigmas = None if sampler.model_wrap_cfg.classic_ddim_eps_estimation else options["transformer_options"].get("sampling_sigmas")

            self.prepare(unet.model.predictor, sigmas[-(steps + 1) :] if sigmas is not None else None)
            modifiers = [*options.get("conditioning_modifiers", ()), self.conditioning_modifier]
            dit = unet.model.diffusion_model
            try:
                with patch.object(unet, "model_options", dict(options, conditioning_modifiers=modifiers)), patch.object(dit, "forward", partial(self.forward, dit.forward)):
                    return original(steps, func)
            finally:
                self.cleanup()

        sampler.launch_sampling = launch_sampling

    def conditioning_modifier(self, model, x, timestep, uncond, cond, cond_scale, model_options, seed):
        self.begin_evaluation(timestep[0].item())
        for flag, group in enumerate((cond, uncond)):
            for index, item in enumerate(group or ()):
                key = (flag, index, tuple(item.get("batch_indices") or ()))
                item["model_conds"]["forecast_keys"] = ForecastKey(key)
        return model, x, timestep, uncond, cond, cond_scale, model_options, seed

    def prepare(self, predictor, sigmas):
        self.real_calls = self.forecast_calls = 0
        self._reset()
        self.sigmas = sigmas.tolist() if sigmas is not None else None

        self.start_sigma = float(predictor.percent_to_sigma(self.start_percent)) * (1 - 1e-6)
        self.end_sigma = float(predictor.percent_to_sigma(self.end_percent)) * (1 + 1e-6)

    def _reset(self):
        self.history = {}
        self.fit = {}
        self.ref_key = self.rate = self.full = None
        self.last_full = self.index = -1
        self.last_gap = self.change = 0
        self.sigma = None

    def cleanup(self):
        self._reset()
        calls = self.real_calls + self.forecast_calls
        if calls:
            logger.info(f"Forecast Cache predicted {self.forecast_calls}/{calls} model calls")

    def _step_position(self, sigma):
        s = self.sigmas
        if not s:
            return self.index + int(sigma != self.sigma)
        for i in range(len(s) - 1):
            if sigma >= s[i + 1]:
                fraction = max(s[i] - sigma, 0.0) / max(s[i] - s[i + 1], 1e-12)
                return min(i + fraction, len(s) - 2)
        return len(s) - 2

    def begin_evaluation(self, sigma):
        self.passes = Counter()
        if self.sigma is not None and sigma > self.sigma:
            self._reset()
        self.step = self._step_position(sigma)
        self.sigma = sigma
        index = int(self.step + 1e-4)
        if index != self.index:
            self.index = index
            self.full = None

    def forward(self, model, x, timestep, *args, forecast_keys=None, **kwargs):
        if not forecast_keys:
            return model(x, timestep, *args, **kwargs)

        options = kwargs["transformer_options"]
        window = options.get("context_window")
        frames = tuple(window.index_list) if window is not None else None

        blocks = tuple(options.get("patches_replace", {}).get("dit", {}))
        rows = x.chunk(len(forecast_keys))
        keys = []
        for cond, row in zip(forecast_keys, rows):
            key = (cond, frames, blocks, row.shape, row.device)
            keys.append((key, self.passes[key]))
            self.passes[key] += 1

        if self.full is None:
            self.full = self._should_compute(keys, rows)
            if self.full:
                self._begin_full_step()
                if self.ref_key not in keys or self.ref_key not in self.history:
                    self.ref_key = keys[0]
                    self.rate = None

        if not self.full and all(k in self.fit and self._fresh(k) for k in keys):
            self.forecast_calls += 1
            return torch.cat([self._forecast(k, row) for k, row in zip(keys, rows)])

        output = model(x, timestep, *args, **kwargs)
        self.real_calls += 1

        if self.full:
            for key, row, result in zip(keys, rows, output.chunk(len(keys))):
                self._observe(key, row, result)

        return output

    def _fresh(self, key):
        return key in self.history and int(self.history[key][-1][0] + 1e-4) == self.last_full

    def _should_compute(self, keys, rows):
        i = self.index
        sigma = self.sigmas[i] if self.sigmas else self.sigma
        if i < 3 or sigma > self.start_sigma or sigma <= self.end_sigma:
            return True
        if self.rate is None or self.ref_key not in keys or not self._fresh(self.ref_key):
            return True
        if i - self.last_full > min(self.last_gap, self.max_skip):
            return True
        _, d, x = self.history[self.ref_key][-1]
        current = rows[keys.index(self.ref_key)][:, : x.shape[1]]
        self.change += (self.rate * (current - x).abs().mean() / d.abs().mean().clamp_min(1e-20)).item()
        return not math.isfinite(self.change) or self.change >= self.reuse_threshold

    def _begin_full_step(self):
        self.history = {k: h for k, h in self.history.items() if self._fresh(k)}
        self.fit = {k: f for k, f in self.fit.items() if k in self.history}
        self.change = 0
        self.last_gap = self.index - self.last_full
        self.last_full = self.index

    def _observe(self, key, x, d):
        hist = [item for item in self.history.get(key, ()) if abs(item[0] - self.step) >= 1e-4][-3:]
        hist.append((self.step, d.to(torch.float32, copy=True), x[:, : d.shape[1]].to(torch.float32, copy=True)))
        self.history[key] = hist
        if len(hist) < 2:
            return

        (_, d1, x1), (_, d2, x2) = hist[-2:]
        dx, dd = x2 - x1, d2 - d1
        if key == self.ref_key:
            distance = dx.abs().mean()
            self.rate = torch.where(distance > 0, dd.abs().mean() / distance, 0.0)

        c = (torch.sum(dd * dx) / torch.sum(dx * dx).clamp_min(1e-20)).clamp_min(0).item()
        num = den = 0.0
        for (ta, da, xa), (tb, db, xb), (tc, dc, xc) in zip(hist, hist[1:], hist[2:]):
            p = (db - da - c * (xb - xa)) * ((tc - tb) / (tb - ta))
            num += torch.sum((dc - db - c * (xc - xb)) * p).item()
            den += torch.sum(p * p).item()
        beta = min(max(num / max(den, 1e-20), 0.0), 1.0)
        self.fit[key] = c, 10 * beta / (9 * beta + 1), d.dtype

    def _forecast(self, key, x):
        hist = self.history[key]
        c, beta, dtype = self.fit[key]
        (t1, d1, x1), (t2, d2, x2) = hist[-2:]
        r1, r2 = d1 - c * x1, d2 - c * x2
        f = torch.lerp(r2, r1, beta * ((t2 - self.step) / (t2 - t1))).add_(x[:, : x2.shape[1]], alpha=c)
        if len(hist) > 2:
            t0, d0, x0 = hist[-3]
            slope_change = (r2 - r1) / (t2 - t1) - (r1 - (d0 - c * x0)) / (t1 - t0)
            f.add_(slope_change, alpha=0.5 * beta * (self.step - t2) ** 2 / (t2 - t1))
        return f.to(dtype)

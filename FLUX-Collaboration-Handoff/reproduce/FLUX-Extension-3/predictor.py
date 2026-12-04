"""Shrink the entire Newton extrapolation correction, using FP32 before BF16."""
import math


def make_predictor(Base):
    class DampedReplay(Base):
        def __init__(self, timesteps, full_indices, order, strength=1.0):
            if not 0 <= strength <= 1 or not math.isfinite(strength):
                raise ValueError("Expected a finite damping strength between 0 and 1")
            self.strength = strength
            super().__init__(timesteps, full_indices, order)
            self.last_prediction = None

        def predict(self):
            if not self.history:
                raise RuntimeError("No true complete-forward residual in history")
            t0, last = self.history[-1]
            degree = len(self.history) - 1
            if self.strength == 1:
                prediction = super().predict()
            elif self.strength == 0 or degree == 0:
                self.effective_orders[0] += 1
                prediction = last
            else:
                self.effective_orders[degree] += 1
                t = self.timesteps[self.position]
                t1, previous = self.history[-2]
                last32, previous32 = last.float(), previous.float()
                slope = (last32 - previous32) / (t0 - t1)
                raw = last32 + (t - t0) * slope
                if degree == 2:
                    t2, oldest = self.history[-3]
                    previous_slope = (previous32 - oldest.float()) / (t1 - t2)
                    curvature = (slope - previous_slope) / (t0 - t2)
                    raw = raw + (t - t0) * (t - t1) * curvature
                prediction = (last32 + self.strength * (raw - last32)).to(dtype=last.dtype)
            self.last_prediction = prediction.detach()
            return prediction

    return DampedReplay


def lagrange_amplification(history, t):
    times = [pair[0] for pair in history]
    total = 0.
    for i, ti in enumerate(times):
        coefficient = 1.
        for j, tj in enumerate(times):
            if i != j:
                coefficient *= (t - tj) / (ti - tj)
        total += abs(coefficient)
    return total

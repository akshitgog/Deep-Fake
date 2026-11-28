"""The three stopping rules: early stopping on validation, a divergence guard, and a time budget."""
import math
import time


class EarlyStopper:
    """Stop when the monitored validation value hasn't improved by min_delta for `patience` evaluations."""

    def __init__(self, patience: int = 3, min_delta: float = 1e-3, mode: str = "min"):
        self.patience, self.min_delta, self.mode = int(patience), float(min_delta), mode
        self.best = math.inf if mode == "min" else -math.inf
        self.bad_evals = 0

    def step(self, value: float) -> bool:
        """Record a value. Returns True if it is a new best."""
        if not math.isfinite(value):
            self.bad_evals += 1
            return False
        better = value < self.best - self.min_delta if self.mode == "min" else value > self.best + self.min_delta
        if better:
            self.best, self.bad_evals = value, 0
            return True
        self.bad_evals += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_evals >= self.patience

    def state_dict(self):
        return {"best": float(self.best), "bad_evals": int(self.bad_evals)}

    def load_state_dict(self, s):
        self.best, self.bad_evals = float(s["best"]), int(s["bad_evals"])


class DivergenceGuard:
    """Flag a run as diverged if the training loss is NaN/inf, or if its moving average rises above
    `factor` x its lowest moving average (checked only after `warmup` batches)."""

    def __init__(self, factor: float = 3.0, ema: float = 0.98, warmup: int = 100):
        self.factor, self.ema_w, self.warmup = float(factor), float(ema), int(warmup)
        self.ema = None
        self.min_ema = math.inf
        self.n = 0
        self.reason = None

    def update(self, loss: float) -> bool:
        """Returns True if training should stop now."""
        self.n += 1
        if not math.isfinite(loss):
            self.reason = f"non-finite loss ({loss}) at batch {self.n}"
            return True
        self.ema = loss if self.ema is None else self.ema_w * self.ema + (1 - self.ema_w) * loss
        if self.n >= self.warmup:
            self.min_ema = min(self.min_ema, self.ema)
            if self.ema > self.factor * self.min_ema:
                self.reason = f"loss EMA {self.ema:.4f} > {self.factor} x min {self.min_ema:.4f} at batch {self.n}"
                return True
        return False

    def state_dict(self):
        return {"ema": self.ema, "min_ema": float(self.min_ema), "n": self.n}

    def load_state_dict(self, s):
        self.ema, self.min_ema, self.n = s["ema"], float(s["min_ema"]), int(s["n"])


class TimeBudget:
    def __init__(self, max_minutes):
        self.limit = None if max_minutes in (None, 0) else float(max_minutes) * 60
        self.start = time.time()

    @property
    def exceeded(self) -> bool:
        return self.limit is not None and time.time() - self.start > self.limit

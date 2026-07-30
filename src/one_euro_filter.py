import math


class LowPassFilter:
    """Standard First-Order Low-Pass Filter."""

    def __init__(self, alpha=0.9):
        self.alpha = alpha
        self.initialized = False
        self.current_value = 0.0

    def filter(self, value: float, alpha: float = None) -> float:
        if alpha is not None:
            self.alpha = max(0.0, min(1.0, alpha))
        if not self.initialized:
            self.current_value = value
            self.initialized = True
        else:
            self.current_value = self.alpha * value + (1.0 - self.alpha) * self.current_value
        return self.current_value


class OneEuroFilter:
    """Industry-standard 1 Euro Filter for zero-jitter, low-latency spatial tracking."""

    def __init__(self, mincutoff=0.01, beta=0.007, dcutoff=1.0):
        self.mincutoff = float(mincutoff)
        self.beta = float(beta)
        self.dcutoff = float(dcutoff)
        self.x_filter = LowPassFilter()
        self.dx_filter = LowPassFilter()
        self.last_time = None

    def _alpha(self, cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, val: float, timestamp: float) -> float:
        if self.last_time is None:
            self.last_time = timestamp
            return self.x_filter.filter(val, alpha=1.0)

        dt = timestamp - self.last_time
        if dt <= 0.0:
            dt = 1e-5
        self.last_time = timestamp

        # Estimate derivative (speed of movement)
        prev_val = self.x_filter.current_value
        dx = (val - prev_val) / dt if self.x_filter.initialized else 0.0
        edx = self.dx_filter.filter(dx, alpha=self._alpha(self.dcutoff, dt))

        # Dynamically scale cutoff frequency based on movement speed
        cutoff = self.mincutoff + self.beta * abs(edx)
        return self.x_filter.filter(val, alpha=self._alpha(cutoff, dt))


class OneEuroFilter2D:
    """Dual-axis 2D spatial coordinate filter."""

    def __init__(self, mincutoff=0.01, beta=0.007, dcutoff=1.0):
        self.x_filter = OneEuroFilter(mincutoff, beta, dcutoff)
        self.y_filter = OneEuroFilter(mincutoff, beta, dcutoff)

    def filter(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        fx = self.x_filter.filter(x, timestamp)
        fy = self.y_filter.filter(y, timestamp)
        return fx, fy
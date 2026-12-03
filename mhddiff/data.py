"""Loading the z = 0 slices written by data_prep/extract_slices.py, and per-channel scaling."""
import numpy as np
import torch


def load_fields(path):
    d = np.load(path)
    fields = d["fields"].astype(np.float32)
    if not np.isfinite(fields).all():
        raise ValueError(f"{path} contains non-finite values")
    meta = {k: d[k] for k in ("channels", "x1", "x2", "runs") if k in d}
    return fields, meta


class ChannelScaler:
    """Per-channel standardisation fitted on the training set.

    center=True : (x - mean_c) / std_c
    center=False: x / rms_c   (scale only; rms = sqrt(E[x^2]) so the data still has unit
                              second moment, matching sigma_data = 1)
    """

    def __init__(self, mean, std):
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.std = torch.as_tensor(std, dtype=torch.float32)

    @classmethod
    def fit(cls, fields, center=True):
        x = fields.astype(np.float64)
        if center:
            mean = x.mean(axis=(0, 2, 3))
            std = x.std(axis=(0, 2, 3))
        else:
            mean = np.zeros(x.shape[1])
            std = np.sqrt((x ** 2).mean(axis=(0, 2, 3)))
        return cls(mean, std)

    def _b(self, t, ref):
        return t.to(ref.device).reshape(1, -1, 1, 1)

    def normalize(self, x):
        return (x - self._b(self.mean, x)) / self._b(self.std, x)

    def denormalize(self, x):
        return x * self._b(self.std, x) + self._b(self.mean, x)

    def state_dict(self):
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_state_dict(cls, s):
        return cls(s["mean"], s["std"])

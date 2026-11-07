#!/usr/bin/env python
"""moment_probe.py -- pin down the MOMENT API before writing the real test.
Run in the `moment` env.  Prints what the model accepts and returns."""
import numpy as np, torch, inspect
from momentfm import MOMENTPipeline

for task in ("reconstruction", "forecasting"):
    print("=" * 60); print("task_name =", task)
    try:
        kw = {"task_name": task}
        if task == "forecasting":
            kw.update({"forecast_horizon": 1, "freeze_encoder": True,
                       "freeze_embedder": True, "head_dropout": 0.1})
        m = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-small", model_kwargs=kw)
        m.init(); m.eval()
        print("forward signature:", inspect.signature(m.forward))
        B, Ch, L = 2, 1, 512
        x = torch.randn(B, Ch, L)
        mask = torch.ones(B, L); mask[:, :400] = 0          # left padding masked
        with torch.no_grad():
            o = m(x_enc=x, input_mask=mask)
        print("output type:", type(o).__name__)
        for f in dir(o):
            if f.startswith("_"): continue
            v = getattr(o, f)
            if hasattr(v, "shape"): print(f"   .{f}: shape {tuple(v.shape)}")
            elif isinstance(v, (int, float)): print(f"   .{f}: {v}")
        # does masking a middle block change the output?
        m2 = mask.clone(); m2[:, 480:488] = 0
        with torch.no_grad():
            o2 = m(x_enc=x, input_mask=m2)
        for f in ("reconstruction", "forecast"):
            if hasattr(o, f) and getattr(o, f) is not None:
                d = (getattr(o, f) - getattr(o2, f)).abs().max().item()
                print(f"   mask sensitivity on .{f}: max|delta| = {d:.6f}")
    except Exception as e:
        print("FAILED:", type(e).__name__, e)

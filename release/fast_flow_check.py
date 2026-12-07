#!/usr/bin/env python3
"""fast_flow_check.py [--device cuda:0]: renderer-v5/fast_flow.sample against model_v2.sample on the conditions of a real chunk.

Same conditions and the same starting noise through both samplers; prints the SNR of fast_flow's latent against model_v2.sample's
for float32 / float16 / bfloat16 and the time of each sampler (median of 5)."""
import argparse, json, statistics, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'renderer-v5'))
import numpy as np
import torch

TEXT = '語音合成是讓機器把文字唸出來的技術。好的語音合成不只要唸對每一個字，還要把停頓放在對的地方。'

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--device', default='cuda:0'); a = ap.parse_args()
    import engine as E
    import fast_flow
    eng = E.Engine(device=a.device)
    dev = eng.dev
    sync = {'cuda': torch.cuda.synchronize, 'mps': torch.mps.synchronize}.get(dev.type, lambda: None)
    cap = {}
    real = fast_flow.sample
    def grab(flow, cond, uncond, valid, steps, guidance, z0, dtype=torch.float32):
        cap.update(cond=cond, uncond=uncond, valid=valid, steps=steps, guidance=guidance)
        return real(flow, cond, uncond, valid, steps, guidance, z0, dtype)
    fast_flow.sample = grab; eng.synth(TEXT, seed=0); fast_flow.sample = real
    flow, c, u, vm = eng.system.flow, cap['cond'], cap['uncond'], cap['valid']

    def reference():
        g = torch.Generator(device=dev).manual_seed(0)
        with torch.inference_mode():
            return E.sample(flow, c, vm, cap['steps'], cap['guidance'], u, g).float()
    def fast(dtype):
        z0 = torch.randn((*vm.shape, flow.latent_dim), device=dev, generator=torch.Generator(device=dev).manual_seed(0)) * vm[..., None]
        return fast_flow.sample(flow, c, u, vm, cap['steps'], cap['guidance'], z0, dtype)
    def timeit(fn):
        fn(); ts = []
        for _ in range(5):
            sync(); t = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t)
        return round(statistics.median(ts) * 1000, 1)

    ref = reference().cpu().numpy()
    print(json.dumps(dict(sampler='model_v2.sample', device=str(dev), frames=int(vm.shape[1]), ms=timeit(reference))), flush=True)
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        if dev.type == 'cpu' and dt != torch.float32:
            continue
        out = fast(dt).cpu().numpy()
        snr = float(10 * np.log10((ref.astype(np.float64) ** 2).sum() / max(((ref - out).astype(np.float64) ** 2).sum(), 1e-30)))
        print(json.dumps(dict(sampler='fast_flow.sample', dtype=str(dt)[6:], snr_db=round(snr, 1), ms=timeit(lambda: fast(dt)))), flush=True)

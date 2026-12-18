#!/usr/bin/env python3
"""mlx_check.py [--n 20]: Apple silicon check of the MLX backend (renderer-v5/mlx_backend.py) against PyTorch MPS.

1. flow: the same captured conditions and starting noise through the PyTorch flow (float32, model_v2's Euler loop) and the MLX
   flow (float16, and the options), SNR of the final latent;
2. text encoder: Barbet states from PyTorch and from barbet.mlx, cosine similarity;
3. speed: synth() of --n different sentences (each sentence once, so every length is new, as in real use), PyTorch MPS against
   Engine(mlx=True), same seed; also the streaming generator's time to first audio.
Prints one JSON line per measurement."""
import argparse, json, statistics, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'renderer-v5'))
import numpy as np
import torch

SENTENCES = ['出門的時候記得順便把垃圾拿去丟。', '今天天氣很好，我們去公園散步吧。', '這個 model 的 learning rate 要調小一點，不然 loss 會爆掉。',
             '臺北 101 一共有 101 層樓。', '請問您明天下午三點有空嗎？', '我想一想，好吧，就這樣決定了。', '他還沒還錢。',
             '今天我們要講的是語音合成，就是讓機器把文字唸出來，而且要唸得自然，停頓也要放在對的地方。', '歡迎收聽今天的節目。',
             '[台語]阮阿母逐日去菜市仔買雞肉。', '這家店的滷肉飯真的很好吃，下次再來。', '火車誤點了二十分鐘，大家只好在月台上等。',
             '如果您已經繳款，請忽略這通電話，謝謝。', '我們下週同一時間再見。', '這本書我看了三遍，每一次都有新的發現。',
             '颱風明天晚上登陸，請大家做好防颱準備。', '會議改到星期四早上十點，地點不變。', '小明把作業忘在家裡，只好打電話請媽媽送來。',
             '這條路晚上很暗，騎車要小心。', '感謝每一位提出問題、送出修改與參與討論的貢獻者。']


def snr(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(10 * np.log10((a ** 2).sum() / max(((a - b) ** 2).sum(), 1e-30)))


def timed(eng, text, **kw):
    torch.mps.synchronize(); t = time.perf_counter(); y, info = eng.synth(text, seed=0, **kw); torch.mps.synchronize()
    return time.perf_counter() - t, y, info


def first_audio(eng, text):
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in eng.synth_stream(text, seed=0):
        return time.perf_counter() - t


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=20); a = ap.parse_args()
    import mlx.core as mx
    import engine as E
    from mlx_backend import MLXFlow, MLXTextEncoder
    from common import RELEASE
    texts = SENTENCES[:a.n]
    eng = E.Engine(device='mps')

    # 1. flow parity on captured inputs
    import fast_flow
    cap = {}
    real = fast_flow.sample
    def grab(flow, cond, uncond, valid, steps, guidance, z0, dtype=torch.float32):
        cap.update(cond=cond, uncond=uncond, valid=valid, steps=steps, guidance=guidance)
        return real(flow, cond, uncond, valid, steps, guidance, z0, dtype)
    fast_flow.sample = grab; eng.synth(SENTENCES[7], seed=0); fast_flow.sample = real
    flow = eng.system.flow; c, u, vm = cap['cond'], cap['uncond'], cap['valid']
    z0 = torch.randn((*vm.shape, flow.latent_dim), device='mps', generator=torch.Generator(device='mps').manual_seed(0)) * vm[..., None]
    with torch.inference_mode():
        z = z0.clone()
        for k in range(cap['steps']):
            t = z.new_full((1,), k / cap['steps']); v = flow(z, t, c, vm); w = flow(z, t, u, vm); v = w + cap['guidance'] * (v - w)
            z = (z + v / cap['steps']) * vm[..., None]
        ref = z.float().cpu().numpy()
    for tag, dt, q in [('float32', mx.float32, None), ('float16', mx.float16, None), ('bfloat16', mx.bfloat16, None), ('float16+int8', mx.float16, 8)]:
        m = MLXFlow.from_torch(flow, dtype=dt, quantize=q)
        print(json.dumps(dict(check='flow', backend=tag, frames=int(vm.shape[1]), per_frame_guidance=torch.is_tensor(cap['guidance']),
                              latent_snr_db=round(snr(ref, m.sample(c, u, vm, cap['steps'], cap['guidance'], z0).numpy()), 1))), flush=True)
        if tag == 'float16':
            # Also verify CFG schedule + per-frame tail guidance parity
            sched = E.parse_guidance('linear:2.5:1.1')
            g_ref = [eng.guide(E.guidance_at(sched, k, cap['steps']), (cap['guidance'] - E.CFG) / (min(eng.tail_guidance[0], E.CFG) - E.CFG)) if torch.is_tensor(cap['guidance']) else E.guidance_at(sched, k, cap['steps']) for k in range(cap['steps'])]
            with torch.inference_mode():
                zs = z0.clone()
                for k in range(cap['steps']):
                    t = zs.new_full((1,), k / cap['steps']); v = flow(zs, t, c, vm); wv = flow(zs, t, u, vm); v = wv + g_ref[k] * (v - wv)
                    zs = (zs + v / cap['steps']) * vm[..., None]
                ref_s = zs.float().cpu().numpy()
            print(json.dumps(dict(check='flow_schedule', backend=tag, schedule='linear:2.5:1.1',
                                  latent_snr_db=round(snr(ref_s, m.sample(c, u, vm, cap['steps'], g_ref, z0).numpy()), 1))), flush=True)
        del m

    # 2. text encoder parity
    te = MLXTextEncoder(RELEASE, eng.dev)
    for text in (SENTENCES[0], SENTENCES[7]):
        ids = eng.render_ids([{'role': 'user', 'content': text}])
        with torch.inference_mode():
            r = eng.states(ids).cpu().numpy()
        h = te(ids).cpu().numpy()
        cos = float(np.mean((h * r).sum(-1) / (np.linalg.norm(h, axis=-1) * np.linalg.norm(r, axis=-1))))
        print(json.dumps(dict(check='text_encoder', tokens=len(ids), cosine=round(cos, 5))), flush=True)
    del te

    # 3. speed: every sentence once (new lengths), after one warm-up sentence
    def run(eng, tag):
        timed(eng, '暖機用的一句話。'); first_audio(eng, '暖機用的一句話。')
        ts, rtf = [], []
        for text in texts:
            dt, y, info = timed(eng, text); ts.append(dt); rtf.append(dt / info['seconds'])
        ft = [first_audio(eng, text) for text in texts[:5]]
        print(json.dumps(dict(check='speed', backend=tag, sentences=len(texts), median_s=round(statistics.median(ts), 3), max_s=round(max(ts), 3),
                              median_rtf=round(statistics.median(rtf), 3), stream_first_audio_s=round(statistics.median(ft), 3))), flush=True)
    run(eng, 'torch-mps')
    del eng; torch.mps.empty_cache()
    run(E.Engine(device='mps', mlx=True), 'mlx')

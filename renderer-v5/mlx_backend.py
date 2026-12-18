"""MLX backend for Apple silicon: the flow and the frozen Barbet text encoder off the PyTorch MPS path.

    eng = Engine(device='mps', mlx=True)            # or mlx_backend.enable(eng) on an engine made with device='mps'

What runs where with mlx=True:
  flow (354 M parameters, 2 x 8 calls per chunk)   MLX, float16 by default.  Everything that does not change over the Euler steps
                                                    (global condition and its 36 per-block projections, the hard / context / known
                                                    input terms) is computed once per chunk, the conditional and unconditional passes
                                                    run as one batch of two.
  Barbet text encoder (Engine.states)              barbet.mlx (OpenFormosa/Barbet), bfloat16 like the released weights.
  everything else                                   unchanged (PyTorch on MPS / CPU).

The noise is still drawn by PyTorch with the same generator, so a seed means the same starting point on both paths.  Measured
parity and speed: docs/inference.md (Apple silicon).  Needs `pip install mlx` and the `barbet` package with its MLX extra
(pip install "barbet[mlx] @ git+https://github.com/OpenFormosa/Barbet").
"""
from __future__ import annotations

import math
from dataclasses import fields

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch


def _mx(x, dtype=None):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        x = x.detach().to('cpu')
        x = x.float() if x.is_floating_point() else x
        x = mx.array(x.numpy())
    return x.astype(dtype) if dtype is not None and mx.issubdtype(x.dtype, mx.floating) else x


class Block(nn.Module):
    """SequenceBlock: x + ff(causal depthwise conv(norm(x))), then the mask"""
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv_w = mx.zeros((3, width))      # tap k multiplies x[t - (2 - k) * dilation]
        self.conv_b = mx.zeros((width,))
        self.ff0 = nn.Linear(width, 4 * width)
        self.ff2 = nn.Linear(4 * width, width)
        self.dilation = dilation

    def __call__(self, x, mask):
        h = self.norm(x)
        d, T = self.dilation, x.shape[1]
        p = mx.pad(h, [(0, 0), (2 * d, 0), (0, 0)])
        w = self.conv_w.astype(h.dtype)
        h = p[:, :T] * w[0] + p[:, d:d + T] * w[1] + p[:, 2 * d:2 * d + T] * w[2] + self.conv_b.astype(h.dtype)
        x = x + self.ff2(nn.silu(self.ff0(h)))
        return x * mask


class MLXFlow(nn.Module):
    def __init__(self, latent_dim, condition_dim, width, depth, style_dim, speaker_dim, rec_n):
        super().__init__()
        self.latent_dim, self.width = latent_dim, width
        self.input = nn.Linear(latent_dim, width)
        self.hard = nn.Linear(condition_dim, width)
        self.context = nn.Linear(condition_dim, width, bias=False)
        self.known = nn.Linear(latent_dim, width, bias=False)
        self.time0 = nn.Linear(32, width)
        self.time2 = nn.Linear(width, width)
        self.fine = [Block(width, 1 + i % 3) for i in range(depth)]
        self.coarse = [Block(width, 1 + i % 3) for i in range(depth)]
        self.refine = [Block(width, 1 + i % 3) for i in range(depth)]
        self.down = nn.Linear(2 * width, width)
        self.up = nn.Linear(width, 2 * width)
        self.out_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, latent_dim)
        # global condition (computed once per chunk, kept in float32 like the PyTorch code)
        self.spk0 = nn.Linear(speaker_dim, width); self.spk2 = nn.Linear(width, width)
        self.style_norm = nn.LayerNorm(style_dim); self.style1 = nn.Linear(style_dim, width); self.style3 = nn.Linear(width, width)
        self.spk_null = mx.zeros((width,)); self.style_null = mx.zeros((width,))
        self.cond_norm = nn.LayerNorm(width)
        self.cond_blocks = [nn.Linear(width, width) for _ in range(3 * depth)]
        self.rec_n = rec_n
        if rec_n:
            self.rec0 = nn.Linear(2 * rec_n, width); self.rec2 = nn.Linear(width, width)
            self.rec_mean = mx.zeros((rec_n,)); self.rec_sd = mx.ones((rec_n,))

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_torch(cls, flow, dtype=mx.float16, quantize=None, group_size=64):
        sd = {k: v.detach().float().cpu() for k, v in flow.state_dict().items()}
        depth = len(flow.fine); width = flow.input.out_features
        rec_n = sd['rec_mean'].shape[0] if 'rec_mean' in sd else 0
        m = cls(flow.latent_dim, flow.condition_dim, width, depth, sd['style_in.0.weight'].shape[0], sd['spk_in.0.weight'].shape[1], rec_n)
        ren = {'time.0.': 'time0.', 'time.2.': 'time2.', 'output.0.': 'out_norm.', 'output.1.': 'out.', 'spk_in.0.': 'spk0.', 'spk_in.2.': 'spk2.',
               'style_in.0.': 'style_norm.', 'style_in.1.': 'style1.', 'style_in.3.': 'style3.', 'rec_in.0.': 'rec0.', 'rec_in.2.': 'rec2.'}
        w = []
        for k, v in sd.items():
            if k.startswith(('identity.', 'history.')):
                continue
            nk = k
            for a, b in ren.items():
                if nk.startswith(a):
                    nk = b + nk[len(a):]
            for part in ('fine', 'coarse', 'refine'):
                if nk.startswith(part + '.'):
                    nk = nk.replace('.ff.0.', '.ff0.').replace('.ff.2.', '.ff2.')
                    if nk.endswith('.conv.weight'):
                        nk = nk.replace('.conv.weight', '.conv_w'); v = v[:, 0, :].t().contiguous()      # [C,1,3] -> [3,C]
                    elif nk.endswith('.conv.bias'):
                        nk = nk.replace('.conv.bias', '.conv_b')
            w.append((nk, mx.array(v.numpy())))
        m.load_weights(w, strict=True)
        # the big per-step layers in `dtype`; the once-per-chunk global condition stays float32
        big = lambda p, mod: isinstance(mod, nn.Linear) and mod.weight.shape[1] % group_size == 0 and p.split('.')[0] in ('input', 'hard', 'context', 'known', 'fine', 'coarse', 'refine', 'down', 'up', 'out', 'time0', 'time2')
        if quantize:
            nn.quantize(m, group_size=group_size, bits=quantize, class_predicate=big)
        for name, mod in m.named_modules():
            if name.split('.')[0] in ('fine', 'coarse', 'refine', 'out_norm', 'input', 'hard', 'context', 'known', 'down', 'up', 'out', 'time0', 'time2'):
                mod.update(nn.utils.tree_map(lambda x: x.astype(dtype) if mx.issubdtype(x.dtype, mx.floating) else x, mod.parameters()))
        m.dtype = dtype
        mx.eval(m.parameters())
        return m

    # ---------------------------------------------------------------- per-chunk constants
    def global_condition(self, c, b):
        f32 = mx.float32
        spk = mx.broadcast_to(self.spk_null.astype(f32), (b, self.width))
        if c.get('speaker') is not None:
            e = self.spk2(nn.silu(self.spk0(c['speaker'].astype(f32))))
            m = c.get('speaker_mask')
            spk = e if m is None else mx.where(m[:, None], e, spk)
        style = mx.broadcast_to(self.style_null.astype(f32), (b, self.width))
        if c.get('style') is not None:
            e = self.style3(nn.silu(self.style1(self.style_norm(c['style'].reshape(b, -1).astype(f32)))))
            m = c.get('style_mask')
            style = e if m is None else mx.where(m[:, None], e, style)
        g = spk + style
        if self.rec_n and c.get('rec') is not None:
            m = c['rec_mask'].astype(f32)
            z = mx.clip((c['rec'].astype(f32) - self.rec_mean) / self.rec_sd, -3, 3)
            z = mx.where(mx.isnan(z), 0.0, z) * m
            g = g + self.rec2(nn.silu(self.rec0(mx.concatenate([z, m], -1)))) * mx.max(m, -1, keepdims=True)
        return self.cond_norm(g)

    def constants(self, c, vm):
        """everything that does not depend on z or t: (base input term [B,T,W], 36 block injections [B,1,W])"""
        b = vm.shape[0]
        dt = self.dtype; v = vm[..., None].astype(dt)
        base = self.hard(c['hard'].astype(dt) * v)
        if c.get('context') is not None:
            base = base + self.context(c['context'].astype(dt) * v)
        if c.get('known') is not None:
            base = base + self.known(c['known'].astype(dt) * c['known_mask'][..., None].astype(dt))
        g = self.global_condition(c, b)
        inj = mx.stack([layer(g) for layer in self.cond_blocks], 0)[:, :, None, :].astype(dt)     # [36,B,1,W]
        return base, inj

    # ---------------------------------------------------------------- one velocity evaluation
    def velocity(self, z, t, base, inj, vm, pm):
        dt = self.dtype; b, T, _ = z.shape
        freq = mx.exp(mx.arange(16, dtype=mx.float32) * (-math.log(10000) / 15))
        phase = t.astype(mx.float32)[:, None] * freq[None] * 1000
        time = self.time2(nn.silu(self.time0(mx.concatenate([mx.sin(phase), mx.cos(phase)], -1).astype(dt))))[:, None]
        v = vm[..., None].astype(dt); pv = pm[..., None].astype(dt)
        h = (self.input(z.astype(dt) * v) + base + time) * v
        k = 0
        for blk in self.fine:
            h = blk(h + inj[k], v); k += 1
        skip = h
        if T % 2:
            h = mx.pad(h, [(0, 0), (0, 1), (0, 0)])
        coarse = self.down(h.reshape(b, -1, 2 * self.width)) * pv
        for blk in self.coarse:
            coarse = blk(coarse + inj[k], pv); k += 1
        h = skip + self.up(coarse).reshape(b, -1, self.width)[:, :T]
        for blk in self.refine:
            h = blk(h + inj[k], v); k += 1
        return (self.out(self.out_norm(h)) * v).astype(mx.float32)

    # ---------------------------------------------------------------- Euler sampler with classifier-free guidance
    def sample(self, cond, uncond, valid_mask, steps, guidance, z0):
        """cond / uncond: FlowConditions dataclasses (torch); valid_mask [B,T] bool; z0 the starting noise (already masked).
        guidance: a number, a per-frame tensor [B or 1, T, 1] (TAIL_GUIDANCE), or a sequence of length `steps` of either (CFG schedule).
        -> torch [B,T,D]"""
        c = {f.name: _mx(getattr(cond, f.name)) for f in fields(cond)}
        for bad in ('history', 'identity'):
            if c.get(bad) is not None:
                raise ValueError(f'MLX flow: {bad} input is not supported')
        vm = _mx(valid_mask); b, T = vm.shape
        pm = mx.pad(vm, [(0, 0), (0, T % 2)]).reshape(b, -1, 2).any(-1)
        base, inj = self.constants(c, vm)

        if isinstance(guidance, (list, tuple)):
            if len(guidance) != steps:
                raise ValueError(f'MLX flow: guidance schedule length {len(guidance)} != steps {steps}')
            step_has_cfg = [torch.is_tensor(gk) or gk != 1.0 for gk in guidance]
            step_g = [_mx(gk, mx.float32) if torch.is_tensor(gk) else mx.array(gk, dtype=mx.float32) for gk in guidance]
        elif torch.is_tensor(guidance):
            step_has_cfg = [True] * steps
            step_g = [_mx(guidance, mx.float32)] * steps
        else:
            has_cfg = guidance != 1.0
            step_has_cfg = [has_cfg] * steps
            step_g = [mx.array(guidance, dtype=mx.float32)] * steps

        if any(step_has_cfg):
            u = {f.name: _mx(getattr(uncond, f.name)) for f in fields(uncond)}
            ub, ui = self.constants(u, vm)
            base2 = mx.concatenate([base, ub], 0); inj2 = mx.concatenate([inj, ui], 1)
            vm2, pm2 = mx.concatenate([vm, vm], 0), mx.concatenate([pm, pm], 0)
        else:
            base2 = inj2 = vm2 = pm2 = None

        z = _mx(z0, mx.float32); vmf = vm[..., None].astype(mx.float32)
        for k in range(steps):
            t = mx.full((b,), k / steps, dtype=mx.float32)
            if step_has_cfg[k]:
                out = self.velocity(mx.concatenate([z, z], 0), mx.concatenate([t, t], 0), base2, inj2, vm2, pm2)
                v = out[b:] + step_g[k] * (out[:b] - out[b:])
            else:
                v = self.velocity(z, t, base, inj, vm, pm)
            z = (z + v / steps) * vmf
        mx.eval(z)
        return torch.from_numpy(np.array(z))

    # ---------------------------------------------------------------- drop-in for the PyTorch flow (streaming path)
    def __call__(self, z, t, cond, valid_mask=None):
        """same signature and result as the PyTorch flow (torch tensors in and out); constants are recomputed per call"""
        c = {f.name: _mx(getattr(cond, f.name)) for f in fields(cond)}
        zz = _mx(z, mx.float32); b, T, _ = zz.shape
        vm = mx.ones((b, T), dtype=mx.bool_) if valid_mask is None else _mx(valid_mask)
        pm = mx.pad(vm, [(0, 0), (0, T % 2)]).reshape(b, -1, 2).any(-1)
        base, inj = self.constants(c, vm)
        out = self.velocity(zz, _mx(t, mx.float32).reshape(-1) * mx.ones((b,)), base, inj, vm, pm)
        mx.eval(out)
        return torch.from_numpy(np.array(out)).to(z.device, z.dtype)


class MLXTextEncoder:
    """Engine.states with barbet.mlx: ids -> final hidden states [L, 1536] (float32 torch tensor on the engine device)"""
    def __init__(self, path, device, dtype='bfloat16', quantize=None):
        from barbet.mlx import BarbetMLX
        self.model = BarbetMLX.from_pretrained(str(path), dtype=dtype, quantize=quantize)
        self.device = device

    def __call__(self, ids):
        h = self.model(self.model.embed_tokens(mx.array([list(ids)])))[0].astype(mx.float32)
        mx.eval(h)
        return torch.from_numpy(np.array(h)).to(self.device)


def enable(engine, flow_dtype='float16', flow_quantize=None, text_encoder=True, text_dtype='bfloat16', free_torch=True):
    """switch an Engine to the MLX backend in place.  flow_quantize: None (default), 8 or 4 bits for the flow's linear layers
    (no faster on an M5 Max: the flow is compute-bound at speech lengths; int8 halves its memory).  free_torch: drop the PyTorch
    copies that are no longer used (flow weights stay: training code and the streaming fallback read their config)."""
    from common import RELEASE
    dt = {'float16': mx.float16, 'bfloat16': mx.bfloat16, 'float32': mx.float32}[flow_dtype]
    engine.flow_mlx = MLXFlow.from_torch(engine.system.flow, dtype=dt, quantize=flow_quantize)
    if text_encoder:
        engine.text_mlx = MLXTextEncoder(RELEASE, engine.dev, dtype=text_dtype)
        if free_torch:
            engine.lm = None
            if engine.dev.type == 'mps':
                torch.mps.empty_cache()
    return engine

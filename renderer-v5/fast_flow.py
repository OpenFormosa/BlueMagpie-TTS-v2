"""Faster Euler sampling for the renderer flow (FlowV2 / FlowV4d / FlowV6f), same result as model_v2.sample.

model_v2.sample calls the flow 2 x steps times per chunk (classifier-free guidance), and every call recomputes what does not depend
on z or t: the global condition (speaker / style / recording) and its 36 per-block projections, and the hard / context / known input
terms.  Here those are computed once per chunk, and the conditional and unconditional passes run as one batch of two.  The blocks,
weights and arithmetic are the flow's own, so in float32 the latent matches model_v2.sample to rounding (about 120 dB SNR on a
355-frame chunk).  `dtype=torch.float16` / `torch.bfloat16` runs the flow under autocast (CUDA): faster again, 59 dB / 41 dB.

    z = sample(flow, cond, uncond, valid_mask, steps, guidance, z0, dtype=torch.float32)

guidance is a number, or a tensor [B or 1, T, 1] with one value per latent frame (Engine.tail_guidance).
"""
import math

import torch
import torch.nn.functional as F


def supported(flow):
    """the flow has the v2 global-condition layout this sampler restructures (every released renderer does)"""
    return hasattr(flow, 'cond_blocks') and hasattr(flow, 'global_condition')


def _constants(flow, c, valid, dtype):
    v = valid[..., None].to(dtype)
    base = flow.hard(c.hard.to(dtype) * v)
    if c.context is not None:
        base = base + flow.context(c.context.to(dtype) * v)
    if getattr(c, 'known', None) is not None:
        base = base + flow.known((c.known * c.known_mask[..., None]).to(dtype))
    if getattr(c, 'history', None) is not None or getattr(c, 'identity', None) is not None:
        raise ValueError('fast_flow: history / identity inputs are not used by the v2 renderers')
    g = flow.global_condition(c, valid.shape[0], dtype)
    inject = torch.stack([layer(g) for layer in flow.cond_blocks], 0)[:, :, None, :]      # [blocks, B, 1, W]
    return base, inject


def _velocity(flow, z, t, base, inject, valid, paired, dtype):
    b, frames, _ = z.shape
    freq = torch.exp(torch.arange(16, device=z.device, dtype=z.dtype) * (-math.log(10000) / 15))
    phase = t[:, None] * freq[None] * 1000
    time = flow.time(torch.cat([phase.sin(), phase.cos()], -1).to(dtype))[:, None]
    v, pv = valid[..., None].to(dtype), paired[..., None].to(dtype)
    h = (flow.input(z.to(dtype) * v) + base + time) * v
    k = 0
    for block in flow.fine:
        h = block(h + inject[k], valid); k += 1
    skip = h
    coarse = flow.down(F.pad(h, (0, 0, 0, frames % 2)).reshape(b, -1, 2 * h.shape[-1])) * pv
    for block in flow.coarse:
        coarse = block(coarse + inject[k], paired); k += 1
    h = skip + flow.up(coarse).reshape(b, -1, h.shape[-1])[:, :frames]
    for block in flow.refine:
        h = block(h + inject[k], valid); k += 1
    return (flow.output(h) * v).float()


@torch.inference_mode()
def sample(flow, cond, uncond, valid_mask, steps, guidance, z0, dtype=torch.float32):
    """z0: the starting noise, already multiplied by the mask (as model_v2.sample draws it) -> latent [B, T, D] float32;
    guidance: a number, or per-frame values [B or 1, T, 1]"""
    b, frames = valid_mask.shape
    paired = F.pad(valid_mask, (0, frames % 2), value=False).reshape(b, -1, 2).any(-1)
    if torch.is_tensor(guidance):
        guidance, cfg = guidance.float(), True
    else:
        cfg = guidance != 1.0
    amp = torch.autocast(z0.device.type, dtype=dtype, enabled=dtype != torch.float32)
    with amp:
        base, inject = _constants(flow, cond, valid_mask, dtype)
        if cfg:
            ub, ui = _constants(flow, uncond, valid_mask, dtype)
            base, inject = torch.cat([base, ub]), torch.cat([inject, ui], 1)
            vm, pm = torch.cat([valid_mask, valid_mask]), torch.cat([paired, paired])
        else:
            vm, pm = valid_mask, paired
        z = z0.float()
        for k in range(steps):
            t = z.new_full((vm.shape[0],), k / steps)
            if cfg:
                out = _velocity(flow, torch.cat([z, z]), t, base, inject, vm, pm, dtype)
                v = out[b:] + guidance * (out[:b] - out[b:])
            else:
                v = _velocity(flow, z, t, base, inject, vm, pm, dtype)
            z = (z + v / steps) * valid_mask[..., None]
    return z

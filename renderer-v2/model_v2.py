"""v2 renderer: the trained goal6 renderer + two global voice conditions.

  style    Barbet states of the system block of the prompt  <|system|>{voice description}\\n<|user_channel|>{text}\\n
           (mean over the block and its last token, 2 x 1536) -- the transcript states (`context`) are also read from that
           same prompt, so the description reaches the flow both per token and as one global vector
  speaker  192-d CAM++ embedding of a reference utterance (voice cloning)

Either can be absent (learned null vectors).  Both go through a small MLP into one vector per utterance, which every
sequence block receives through its own zero-initialised projection, so at initialisation the network is exactly the
warm-start renderer (step-112968 EMA).  No file under src/ is modified."""
from __future__ import annotations
import json
import numbers
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from barbet_speech.models.acoustic_flow import AcousticFlow, FlowConditions  # noqa: E402

SPEAKER_DIM, STYLE_DIM = 192, 2 * 1536
TRAINABLE = ('score', 'microtiming', 'bridge', 'flow')


@dataclass(frozen=True)
class FlowConditionsV2(FlowConditions):
    speaker: torch.Tensor | None = None        # [B,192] L2-normalised CAM++
    speaker_mask: torch.Tensor | None = None   # [B] bool, False = no reference
    style: torch.Tensor | None = None          # [B,2,1536]
    style_mask: torch.Tensor | None = None     # [B] bool, False = prompt without a description


class FlowV2(AcousticFlow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        w = self.input.out_features
        self.spk_in = nn.Sequential(nn.Linear(SPEAKER_DIM, w), nn.SiLU(), nn.Linear(w, w))
        self.style_in = nn.Sequential(nn.LayerNorm(STYLE_DIM), nn.Linear(STYLE_DIM, w), nn.SiLU(), nn.Linear(w, w))
        self.spk_null = nn.Parameter(torch.randn(w) * 0.02)
        self.style_null = nn.Parameter(torch.randn(w) * 0.02)
        self.cond_norm = nn.LayerNorm(w)
        self.cond_blocks = nn.ModuleList(nn.Linear(w, w) for _ in range(len(self.fine) + len(self.coarse) + len(self.refine)))
        for layer in self.cond_blocks:
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)

    def global_condition(self, conditions, b, dtype):
        spk = self.spk_null.to(dtype).expand(b, -1)
        if getattr(conditions, 'speaker', None) is not None:
            e = self.spk_in(conditions.speaker.to(dtype))
            m = conditions.speaker_mask
            spk = e if m is None else torch.where(m[:, None], e, spk)
        style = self.style_null.to(dtype).expand(b, -1)
        if getattr(conditions, 'style', None) is not None:
            e = self.style_in(conditions.style.reshape(b, -1).float()).to(dtype)
            m = conditions.style_mask
            style = e if m is None else torch.where(m[:, None], e, style)
        return self.cond_norm((spk + style).float()).to(dtype)

    def forward(self, z, t, conditions, valid_mask=None):
        b, frames, d = z.shape
        if d != self.latent_dim or frames == 0 or conditions.hard.shape != (b, frames, self.condition_dim):
            raise ValueError('latent and hard condition contracts do not match')
        valid_mask = torch.ones((b, frames), device=z.device, dtype=torch.bool) if valid_mask is None else valid_mask
        t = torch.as_tensor(t, device=z.device, dtype=z.dtype).expand(b).reshape(b, 1)
        import math
        frequencies = torch.exp(torch.arange(16, device=z.device, dtype=z.dtype) * (-math.log(10000) / 15))
        phase = t * frequencies[None] * 1000
        time = self.time(torch.cat([phase.sin(), phase.cos()], dim=-1))[:, None]
        h = self.input(z * valid_mask[..., None]) + self.hard(conditions.hard * valid_mask[..., None]) + time
        if conditions.context is not None:
            h = h + self.context(conditions.context * valid_mask[..., None])
        if conditions.known is not None or conditions.history is not None or conditions.identity is not None:
            raise ValueError('v2 renderer does not use known/history/identity inputs')
        g = self.global_condition(conditions, b, h.dtype)
        inject = iter(self.cond_blocks)
        h = h * valid_mask[..., None]
        for block in self.fine:
            h = block(h + next(inject)(g)[:, None], valid_mask)
        skip = h
        paired = F.pad(h, (0, 0, 0, frames % 2))
        paired_mask = F.pad(valid_mask, (0, frames % 2), value=False).reshape(b, -1, 2).any(-1)
        coarse = self.down(paired.reshape(b, -1, 2 * h.shape[-1])) * paired_mask[..., None]
        for block in self.coarse:
            coarse = block(coarse + next(inject)(g)[:, None], paired_mask)
        h = skip + self.up(coarse).reshape(b, -1, h.shape[-1])[:, :frames]
        for block in self.refine:
            h = block(h + next(inject)(g)[:, None], valid_mask)
        return self.output(h) * valid_mask[..., None]


class _Hop(nn.Module):
    """stand-in for the codec (only its hop size is needed once latents are cached)"""
    def __init__(self, hop):
        super().__init__()
        self.hop_samples = hop


NEW_PREFIXES = ('flow.spk_in.', 'flow.style_in.', 'flow.spk_null', 'flow.style_null', 'flow.cond_norm.', 'flow.cond_blocks.')
UNUSED_PREFIXES = ('flow.identity.', 'flow.history.', 'flow.known.')


def build_system(old_checkpoint, v2_state=None, device='cpu', keep_codec=False):
    """SpeechSystem of the goal6 run with the flow replaced by FlowV2.
    Warm start = old weights with the old EMA shadow copied in; `v2_state` (a train_v2 checkpoint's 'model' or 'ema'
    dict of the trainable modules) is loaded on top when given."""
    from barbet_speech.config import Config, _decode
    from barbet_speech.training.system import SpeechSystem
    from common import RELEASE
    old = Path(old_checkpoint)
    meta = json.loads((old / 'model_config.json').read_text())      # the bundle's base/: the base system's configuration (no weights of its own)
    spec = json.loads(json.dumps(meta['model_config']).replace('{BUNDLE}', str(old.parent)))
    spec['config']['barbet']['checkpoint_path'] = spec['config']['barbet']['runtime_path'] = RELEASE
    config = _decode(spec['config'], Config, 'config').validate()
    system = SpeechSystem(config, spec['phone_vocab_size'])
    state = torch.load(old / 'frozen_parts.pt', map_location='cpu', weights_only=True)      # the frozen modules; every trainable one comes from the renderer file
    missing, unexpected = system.load_state_dict(state, strict=False); assert not unexpected, unexpected
    del state
    if v2_state is None and (old / 'ema.pt').exists():
        ema = torch.load(old / 'ema.pt', map_location='cpu', weights_only=True)
        params = dict(system.named_parameters())
        with torch.no_grad():
            for name, value in ema['shadow'].items():
                params[name].copy_(value)
        del ema
    f, s = config.flow, config.speaker
    flow = FlowV2(latent_dim=config.codec.latent_dim, width=f.width, depth=f.depth, condition_dim=f.score_width,
                  identity_dim=s.embedding_dim, history_frames=f.history_frames,
                  history_injection='late' if f.history_injection_layer > 0 else 'early')
    missing, unexpected = flow.load_state_dict(system.flow.state_dict(), strict=False)
    assert not unexpected and all(('flow.' + k).startswith(NEW_PREFIXES) for k in missing), (missing, unexpected)
    system.flow = flow
    if v2_state is not None:
        own = system.state_dict()
        assert set(v2_state) == {k for k in own if k.split('.')[0] in TRAINABLE}, 'v2 checkpoint keys differ'
        system.load_state_dict(v2_state, strict=False)
    hop = system.codec.hop_samples
    system.discriminator = None; system.reference = None
    if not keep_codec:
        system.codec = _Hop(hop)
    for name, module in system.named_children():
        active = name in TRAINABLE
        module.requires_grad_(active); module.train(active)
    for name, p in system.named_parameters():
        if name.startswith(UNUSED_PREFIXES):
            p.requires_grad_(False)
    return system.to(device), meta, config


def trainable_state(system):
    return {k: v for k, v in system.state_dict().items() if k.split('.')[0] in TRAINABLE}


def conditions_v2(system, batch):
    c = system.conditions(batch)
    return FlowConditionsV2(hard=c.hard, context=c.context, speaker=batch.get('spk'), speaker_mask=batch.get('spk_mask'),
                            style=batch.get('style'), style_mask=batch.get('style_mask'))


def parse_guidance(text):
    """'2.5' -> 2.5;  'linear:2.5:1.1' -> ('linear', 2.5, 1.1);  'interval:2.5:0.25:0.75' -> ('interval', 2.5, 0.25, 0.75)"""
    kind, *rest = str(text).strip().split(':')
    if not rest:
        return float(kind)
    want = {'linear': 2, 'interval': 3}.get(kind)
    if want is None or len(rest) != want:
        raise ValueError(f'guidance {text!r}: a number, linear:START:END or interval:SCALE:LO:HI')
    return (kind, *map(float, rest))


def guidance_at(guidance, k, steps):
    """Guidance scale of Euler step k of `steps` (the step starts at t = k / steps; t = 0 is the noise, t = 1 the data).

    guidance: a number                 the same at every step (the release default, 2.5);
              ('linear', a, b)         a at the first step, b at the last, linear in between (time-dependent guidance);
              ('interval', s, lo, hi)  s on the steps with lo <= t < hi, 1 elsewhere (guidance in a limited interval,
                                       Kynkaanniemi et al. 2024); a step at 1 skips the unconditional pass;
              a list of `steps` numbers, one per step;  or the same as text (parse_guidance)."""
    if isinstance(guidance, str):
        guidance = parse_guidance(guidance)
    if isinstance(guidance, numbers.Real):
        return float(guidance)
    kind = guidance[0]
    if kind == 'linear':
        a, b = float(guidance[1]), float(guidance[2])
        return a if steps < 2 else a + (b - a) * k / (steps - 1)
    if kind == 'interval':
        s, lo, hi = (float(x) for x in guidance[1:4])
        return s if lo <= k / steps < hi else 1.0
    if len(guidance) != steps:
        raise ValueError(f'{len(guidance)} guidance values for {steps} steps')
    return float(guidance[k])


@torch.no_grad()
def sample(flow, cond, valid_mask, steps=4, guidance=1.0, uncond=None, generator=None):
    """Euler ODE sampler.  guidance != 1: v = v(uncond) + guidance * (v(cond) - v(uncond)); `uncond` is normally the same
    text without description and without speaker (its context from the description-free prompt).  `guidance` may also be a
    schedule over the steps (guidance_at)."""
    b, frames = valid_mask.shape
    z = torch.randn((b, frames, flow.latent_dim), device=cond.hard.device, dtype=cond.hard.dtype, generator=generator)
    z = z * valid_mask[..., None]
    for k in range(steps):
        t = z.new_full((b,), k / steps)
        v = flow(z, t, cond, valid_mask)
        g = guidance_at(guidance, k, steps)
        if g != 1.0:
            u = flow(z, t, uncond, valid_mask)
            v = u + g * (v - u)
        z = (z + v / steps) * valid_mask[..., None]
    return z

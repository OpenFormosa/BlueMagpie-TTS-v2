"""v4 renderer = the v2 renderer (description prompt + CAM++ speaker embedding) with the flow target replaced by the latent of
the compact semantic VAE (semvae.py: 50 Hz x 32, phase-free, unit variance, mHuBERT-aligned).  Everything except the flow's
latent input/output layers is warm-started from a v2 checkpoint (EMA weights).  The training target is computed on the GPU
from the cached codec latent: frozen decoder v2b-ext -> 16 kHz audio -> frozen semantic-VAE encoder (EMA)."""
import sys
from pathlib import Path
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / 'renderer-v2', HERE.parent / 'decoder', HERE.parent / 'renderer-eval/goal6-run'):
    sys.path.insert(0, str(p))
sys.path.insert(0, str(HERE.parent / 'src'))
from common import G, OLD_RUN  # noqa: E402
from semvae import load_semvae  # noqa: E402
from model_v2 import TRAINABLE, UNUSED_PREFIXES, FlowV2, build_system, conditions_v2, sample, trainable_state  # noqa: E402,F401

DECODER = G / 'codec128_decoder.pt'                       # 128-d latent -> 16 kHz (training targets of cached-latent rows)
V2_INIT = G / 'renderer-v2/runs/v2a/step-080000.pt'      # optional template; the bundle builds without it
ENCODER = G / 'codec32_semantic_vae.pt'               # the 32-d semantic VAE; its (frozen) encoder defines the speech latent
DIM = 32
FRESH = ('flow.input.', 'flow.output.')            # layers that touch the target space (re-initialised, higher lr)


def build_system_v4(v2_checkpoint=V2_INIT, v4_state=None, device='cpu'):
    ck = torch.load(v2_checkpoint, map_location='cpu', weights_only=True) if Path(v2_checkpoint).exists() else {'ema': None}
    system, meta, config = build_system(OLD_RUN, ck['ema'], 'cpu')
    del ck
    f, s = config.flow, config.speaker
    flow = FlowV2(latent_dim=DIM, width=f.width, depth=f.depth, condition_dim=f.score_width, identity_dim=s.embedding_dim,
                  history_frames=f.history_frames, history_injection='late' if f.history_injection_layer > 0 else 'early')
    own = flow.state_dict()
    keep = {k: v for k, v in system.flow.state_dict().items() if own[k].shape == v.shape}
    dropped = sorted(set(own) - set(keep))
    assert all(('flow.' + k).startswith(FRESH + UNUSED_PREFIXES) for k in dropped), dropped
    flow.load_state_dict(keep, strict=False)
    system.flow = flow
    if v4_state is not None:
        assert set(v4_state) == {k for k in system.state_dict() if k.split('.')[0] in TRAINABLE}, 'v4 checkpoint keys differ'
        system.load_state_dict(v4_state, strict=False)
    for name, module in system.named_children():
        active = name in TRAINABLE
        module.requires_grad_(active); module.train(active)
    for name, p in system.named_parameters():
        if name.startswith(UNUSED_PREFIXES):
            p.requires_grad_(False)
    return system.to(device), meta, config


class SemTarget(nn.Module):
    """cached codec latent [B,T,128] (raw posterior mean) -> semantic-VAE latent [B,T,32] of the decoded audio.
    The 128-d decoder is loaded on first use: only rows with a cached codec latent need it, and the bundle does not carry it
    (fine-tuning on your own tables uses waveform rows only)."""
    def __init__(self, encoder=ENCODER):
        super().__init__()
        sem, self.step = load_semvae(encoder, 'cpu')
        assert sem.latent_dim == DIM
        self.feat, self.encoder = sem.feat, sem.encoder
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)

    def decode(self, latent):
        if 'decoder' not in self.__dict__:                  # not a submodule: frozen, and absent from checkpoints and DDP
            from codec_io import load_new
            self.__dict__['decoder'] = load_new(str(DECODER), latent.device)[0].requires_grad_(False)
        return self.decoder(latent.float().transpose(1, 2))

    @torch.no_grad()
    def forward(self, latent, mask):
        with torch.autocast('cuda', enabled=False):
            y = self.decode(latent)
            m = (self.feat.logmel(y) - self.feat.mean) / self.feat.std
            return self.encoder(m) * mask[..., None]

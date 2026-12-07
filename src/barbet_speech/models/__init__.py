"""One AudioVAE/AcousticFlow architecture, with configurable model scales."""
from dataclasses import dataclass
from torch import nn
from .audio_vae import AudioVAE, Posterior, LatentNormalizer
from .waveform_decoder import WaveformDecoder, DecoderState
from .discriminators import DiscriminatorBank
from .score_encoder import ScoreEncoder
from .microtiming import MicroTimingEncoder
from .acoustic_bridge import AcousticBridge
from .acoustic_flow import AcousticFlow, FlowConditions
from .reference_encoder import ReferenceEncoder


@dataclass(frozen=True)
class ModelScale:
    codec_width: int = 4
    codec_depth: int = 1
    score_width: int = 32
    score_depth: int = 2
    flow_width: int = 32
    flow_depth: int = 2
    reference_width: int = 32
    reference_depth: int = 2
    identity_dim: int = 32
    discriminator_width: int = 8

    @classmethod
    def tiny(cls):
        return cls()

    @classmethod
    def base(cls):
        return cls(codec_width=56, codec_depth=8, score_width=768, score_depth=7,
                   flow_width=1024, flow_depth=12, reference_width=512, reference_depth=12,
                   identity_dim=256, discriminator_width=32)


def build_models(scale='tiny', *, phone_vocab=256):
    """Build the fixed 48 kHz / 50 Hz / 128-D deployment architecture."""
    if isinstance(scale, str):
        if scale not in ('tiny', 'base'):
            raise ValueError('scale must be tiny/base or an explicit ModelScale')
        scale = getattr(ModelScale, scale)()
    codec = AudioVAE(width=scale.codec_width, latent_dim=128,
                     strides=(5, 4, 4, 3, 4), depth=scale.codec_depth,
                     sample_rate=48000)
    return nn.ModuleDict({'codec': codec,
                          'discriminator': DiscriminatorBank(scale.discriminator_width),
                          'score': ScoreEncoder(phone_vocab, scale.score_width, scale.score_depth),
                          'microtiming': MicroTimingEncoder(scale.score_width, scale.score_width),
                          'bridge': AcousticBridge(1536, scale.score_width),
                          'flow': AcousticFlow(128, scale.flow_width, scale.flow_depth, scale.score_width, scale.identity_dim),
                          'reference': ReferenceEncoder(scale.reference_width, scale.identity_dim, scale.reference_depth)})


def parameter_counts(models):
    return {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}

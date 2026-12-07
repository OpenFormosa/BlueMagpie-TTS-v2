"""Causal BigVGAN-style waveform generator with a bounded streaming API."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .layers import CausalConv1d, LowPass, AliasFreeSnake, MultiReceptiveBlock, sequence_mask


@dataclass
class DecoderState:
    context: torch.Tensor
    frame_cursor: int
    sample_cursor: int
    signature: tuple
    closed: bool = False


class WaveformDecoder(nn.Module):
    def __init__(self, latent_dim=128, width=4, strides=(5, 4, 4, 3, 4), depth=1, *, activation_checkpointing=False,
                 upsample_mode='repeat', output_nonlinearity='tanh'):
        super().__init__()
        if width < 1 or depth < 1 or not strides or any(s < 1 for s in strides):
            raise ValueError('width, depth and strides must be positive')
        self.strides = tuple(strides)
        self.activation_checkpointing = activation_checkpointing
        if upsample_mode not in {'repeat', 'zero_insert', 'learned'} or output_nonlinearity not in {'tanh', 'softsign'}:
            raise ValueError('Unknown explicit prototype decoder numerical policy')
        self.upsample_mode = upsample_mode
        self.output_nonlinearity = output_nonlinearity
        self.hop_samples = math.prod(strides)
        self.latent_dim = latent_dim
        self.signature = (latent_dim, width, self.strides, depth, upsample_mode, output_nonlinearity)
        channels = [width * 2 ** i for i in range(len(strides) + 1)]
        self.input = CausalConv1d(latent_dim, channels[-1], 3)
        self.stages = nn.ModuleList()
        rf = self.input.left_context
        for i, stride in enumerate(reversed(strides)):
            cin, cout = channels[-1 - i], channels[-2 - i]
            if upsample_mode == 'learned':
                upsample = nn.ConvTranspose1d(cin, cout, 2 * stride, stride=stride)
                stage = nn.ModuleDict({'upsample': upsample,
                                       'blocks': nn.Sequential(*(MultiReceptiveBlock(cout) for _ in range(depth)))})
            else:
                stage = nn.ModuleDict({'filter': LowPass(cin, stride), 'conv': CausalConv1d(cin, cout, 3),
                                       'blocks': nn.Sequential(*(MultiReceptiveBlock(cout) for _ in range(depth)))})
            self.stages.append(stage)
            rf = rf * stride + (2 * stride - 1 if upsample_mode == 'learned' else 2 * stride + 2) + depth * MultiReceptiveBlock.left_context
        self.activation = AliasFreeSnake(width)
        self.output = CausalConv1d(width, 1, 7)
        self.left_context_samples = rf + self.activation.left_context + self.output.left_context
        self.receptive_field_samples = self.left_context_samples + 1
        self.context_frames = math.ceil(self.left_context_samples / self.hop_samples) + 1
        self.lookahead_samples = 0
        self.delay_samples = 0  # causal origin; no trimming for a guessed group delay

    def forward(self, latent, sample_lengths=None):
        if latent.ndim != 3 or latent.shape[-1] != self.latent_dim or latent.shape[1] == 0:
            raise ValueError('latent must be non-empty [B,T,latent_dim]')
        h = self.input(latent.transpose(1, 2))
        for stage, stride in zip(self.stages, reversed(self.strides)):
            if self.upsample_mode == 'learned':
                # Zero-padding ConvTranspose is causal: each input contributes
                # to its own frame and the next. Trim only its final kernel tail.
                samples = h.shape[-1] * stride
                h = stage['upsample'](h)[..., :samples]
            elif self.upsample_mode == 'repeat':
                h = h.repeat_interleave(stride, dim=-1)
            else:
                # A fixed polyphase grid retains an intra-frame carrier even
                # for constant conditioning. Gain compensates inserted zeros.
                h = F.pad(h.unsqueeze(-1), (0, stride - 1)).flatten(-2) * stride
            if self.upsample_mode != 'learned':
                h = stage['conv'](stage['filter'](h))
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                for block in stage['blocks']:
                    h = checkpoint(block, h, use_reentrant=False)
            else:
                h = stage['blocks'](h)
        # BF16 rounds tanh(3.5) to exactly1, making its backward gradient zero.
        # Keep the output nonlinearity and waveform in FP32 while convolutions
        # continue to use the explicitly configured mixed precision policy.
        preactivation = self.output(self.activation(h)).float()
        audio = preactivation.tanh() if self.output_nonlinearity == 'tanh' else F.softsign(preactivation)
        if sample_lengths is not None:
            sample_lengths = torch.as_tensor(sample_lengths, device=audio.device, dtype=torch.long)
            if sample_lengths.shape != (latent.shape[0],) or (sample_lengths <= 0).any() or (sample_lengths > audio.shape[-1]).any():
                raise ValueError('invalid sample lengths')
            # Tensor frame padding and the encoder-declared final partial frame only.
            audio = audio[..., :int(sample_lengths.max())]
            audio = audio * sequence_mask(sample_lengths, audio.shape[-1])[:, None]
        return audio

    def stream(self, latent_chunk, state=None, *, final=False, total_samples=None):
        """Recompute only bounded latent context; retained state is independent of document length.

        total_samples may remove only the final encoder-declared partial frame,
        and must be supplied with final=True. Already emitted audio is immutable.
        """
        if self.training:
            raise ValueError('stream requires eval mode')
        if state is not None and (state.closed or state.signature != self.signature):
            raise ValueError('closed or incompatible decoder state')
        if total_samples is not None and not final:
            raise ValueError('total_samples can only trim the final partial frame')
        prefix = latent_chunk[:, :0] if state is None else state.context
        if prefix.shape[0] != latent_chunk.shape[0]:
            raise ValueError('batch identity changed')
        combined = torch.cat((prefix, latent_chunk), dim=1)
        audio = self(combined)[..., prefix.shape[1] * self.hop_samples:]
        frames = (0 if state is None else state.frame_cursor) + latent_chunk.shape[1]
        cursor = 0 if state is None else state.sample_cursor
        if total_samples is not None:
            if not frames * self.hop_samples - self.hop_samples < total_samples <= frames * self.hop_samples or total_samples < cursor:
                raise ValueError('trim exceeds declared final frame padding')
            audio = audio[..., :total_samples - cursor]
        next_state = DecoderState(combined[:, -self.context_frames:].detach().clone(), frames,
                                  cursor + audio.shape[-1], self.signature, final)
        return audio, next_state

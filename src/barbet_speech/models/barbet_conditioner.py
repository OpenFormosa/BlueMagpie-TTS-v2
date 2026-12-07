"""Continuous-state speech adaptation, kept separate from the original LM head."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Literal
import torch
from torch import nn


@dataclass(frozen=True)
class StateCacheKey:
    document_hash: str
    checkpoint_revision: str
    adapter_revision: str
    tokenizer_revision: str
    frontend_revision: str
    controls_hash: str
    precision_policy: str

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()


class BarbetConditioner(nn.Module):
    """Same adapter class for all widths; tiny states are explicit test inputs.

    `joint` allows adapter and upstream gradients. Frozen inputs/adapter use
    `frozen`. This never substitutes random text states for a missing Barbet.
    """
    def __init__(self, hidden_size: int = 1536, adapter_dim: int = 64,
                 path: Literal['frozen','joint'] = 'frozen'):
        super().__init__()
        self.hidden_size = hidden_size
        self.adapter = nn.Sequential(nn.Linear(hidden_size,adapter_dim,bias=False),nn.SiLU(),
                                     nn.Linear(adapter_dim,hidden_size,bias=False))
        nn.init.zeros_(self.adapter[-1].weight)
        self.enabled = True
        self.cache: dict[str,tuple[torch.Tensor,tuple[int,...]]] = {}
        self.configure(path)

    def configure(self, path: str) -> None:
        if path not in ('frozen','joint'):
            raise ValueError('conditioner path must be frozen or joint')
        self.path = path
        self.adapter.requires_grad_(path == 'joint')
        self.train(path == 'joint')
        self.cache.clear()

    def train(self, mode: bool = True):
        # Parent renderer.train() cannot silently put frozen speech adapters in training mode.
        return super().train(mode and getattr(self,'path','joint') == 'joint')

    def forward(self, states: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if states.ndim != 3 or states.shape[-1] != self.hidden_size:
            raise ValueError(f'Expected Barbet states [B,L,{self.hidden_size}]')
        if lengths is not None and (lengths.shape != states.shape[:1] or
                (lengths < 0).any() or (lengths > states.shape[1]).any()):
            raise ValueError('Invalid independent Barbet unit lengths')
        x = states.detach() if self.path == 'frozen' else states
        if self.enabled:
            # Master adapter uses its own precision; native base remains untouched.
            delta = self.adapter(x.to(self.adapter[0].weight.dtype)).to(x.dtype)
            x = x + delta
        if lengths is not None:
            mask = torch.arange(x.shape[1],device=x.device)[None] < lengths[:,None]
            x = x.masked_fill(~mask[:,:,None],0)
        return x

    def from_model(self, model: nn.Module, input_ids: torch.Tensor,
                   attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.path == 'frozen':
            model.eval()
            with torch.no_grad():
                states = model.model(input_ids=input_ids,attention_mask=attention_mask,
                                     use_cache=False,return_dict=True).last_hidden_state
        else:
            states = model.model(input_ids=input_ids,attention_mask=attention_mask,
                                 use_cache=False,return_dict=True).last_hidden_state
        lengths = None if attention_mask is None else attention_mask.sum(1)
        return self(states,lengths)

    def original_logits(self, model: nn.Module, **kwargs):
        """Unmodified original LM path: disabling speech does not patch any layer."""
        return model(**kwargs).logits

    def put_cache(self, key: StateCacheKey, states: torch.Tensor) -> None:
        if self.path != 'frozen':
            raise ValueError('Trainable conditioner cannot cache hidden states')
        versions = tuple(p._version for p in self.parameters())
        self.cache[key.digest()] = (states.detach().clone(),versions)

    def get_cache(self, key: StateCacheKey) -> torch.Tensor | None:
        if self.path != 'frozen':
            raise ValueError('Joint path cannot reuse cached hidden states')
        item = self.cache.get(key.digest())
        if item is None:
            return None
        if item[1] != tuple(p._version for p in self.parameters()):
            self.cache.clear()
            return None
        return item[0].clone()

    def mark_updated(self) -> None:
        self.cache.clear()


def expand_units(states: torch.Tensor, durations: torch.Tensor, lengths: torch.Tensor):
    """Integer duration expansion with independent output lengths, zero padding."""
    if durations.shape != states.shape[:2] or lengths.shape != states.shape[:1]:
        raise ValueError('Expected unit durations [B,L] and unit lengths [B]')
    if durations.dtype not in (torch.int32,torch.int64) or (durations<0).any():
        raise ValueError('Durations must be nonnegative integer ticks')
    rows = []
    for i,n in enumerate(lengths.tolist()):
        if n < 0 or n > states.shape[1] or durations[i,n:].sum() != 0:
            raise ValueError('Padding units must have zero duration')
        rows.append(torch.repeat_interleave(states[i,:n],durations[i,:n],dim=0))
    output_lengths = durations.sum(1)
    out = states.new_zeros((len(rows),int(output_lengths.max().item()) if rows else 0,states.shape[-1]))
    for i,row in enumerate(rows):
        out[i,:len(row)] = row
    return out,output_lengths


def select_unit_states(states: torch.Tensor, unit_token_indices: torch.Tensor,
                       unit_lengths: torch.Tensor, token_lengths: torch.Tensor) -> torch.Tensor:
    """Explicit evidence-backed token alignment; no inferred phone/token matching."""
    if unit_token_indices.ndim != 2 or unit_token_indices.shape[0] != states.shape[0]:
        raise ValueError('Unit token indices must be [B,U]')
    if unit_lengths.shape != token_lengths.shape or unit_lengths.shape != states.shape[:1]:
        raise ValueError('Independent unit/token lengths must be [B]')
    valid = torch.arange(unit_token_indices.shape[1],device=states.device)[None] < unit_lengths[:,None]
    if ((unit_lengths<0)|(unit_lengths>unit_token_indices.shape[1])|(token_lengths<0)|(token_lengths>states.shape[1])).any():
        raise ValueError('Invalid unit or token lengths')
    if ((unit_token_indices<0)&valid).any() or ((unit_token_indices>=token_lengths[:,None])&valid).any():
        raise ValueError('Unit mapping points outside valid text tokens')
    indices=unit_token_indices.masked_fill(~valid,0)
    return states.gather(1,indices[:,:,None].expand(-1,-1,states.shape[-1])).masked_fill(~valid[:,:,None],0)

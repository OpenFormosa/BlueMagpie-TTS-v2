"""The small bundle: the same system with a shorter text encoder and 8-bit weights, made from the full bundle without training
(scripts/build_small.py; docs/small.md).

Three things change:
  text encoder   the first `layers` blocks of Barbet, then one linear map from their output to the state the full encoder would give
                 (StateMap, fitted by ridge regression on plain text), and a second one for the two vectors that carry a voice description
                 (StyleMap)
  weights        every linear layer of the text encoder, the renderer and the VAE, and the word embedding, in 8 bits: one scale per row
  sampling       fewer Euler steps by default (small.json, 'steps')

A bundle is small when it holds small.json; Engine() then uses the functions of this file.  On a CPU the linear layers of the renderer
and the VAE run in 8 bits (torch's dynamic quantization kernels); on other devices their weights are expanded to float32 when they are
loaded.  The text encoder is stored in 8 bits but computed in bfloat16, the precision of the full one: a few channels of its hidden
states are far larger than the rest, and with an 8-bit input the state after 12 blocks was off by 35 % (8-bit weights alone: 2 %).

File format: safetensors.  A weight W [rows, columns] stored in 8 bits is two tensors, 'NAME#q' (int8) and 'NAME#s' (float32, one scale
per row), W = q * s[:, None].  Everything else keeps its name, large tensors in float16."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

CONFIG = 'small.json'
STYLES = 'styles.safetensors'                              # style vectors of chosen voice descriptions, from the full encoder (optional)
Q, S = '#q', '#s'
KEEP32 = 8192                                              # tensors up to this many values stay in float32 (norms, biases, statistics)


def config(bundle):
    """the contents of small.json, or None for the full bundle"""
    p = Path(bundle) / CONFIG
    return json.loads(p.read_text()) if p.exists() else None


def trim_memory():
    """give the memory of the expanded weights, freed after loading, back to the system (glibc keeps it otherwise: 6 GB instead of 3 GB)"""
    import ctypes
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError, AttributeError):                      # not glibc: nothing to do
        pass


# ---------------------------------------------------------------- weights
def quantize(w):
    """[rows, columns] -> (int8 values, float32 scale per row), symmetric"""
    w = w.float(); s = w.abs().amax(1).clamp_min(1e-12) / 127
    return torch.round(w / s[:, None]).clamp_(-127, 127).to(torch.int8), s


def pack(state, names, half=True):
    """a state dict -> the same with the weights called `names` in 8 bits; half: the other large float tensors in float16, the small ones
    in float32 (False = as they are)"""
    out = {}
    for k, v in state.items():
        if k in names:
            out[k + Q], out[k + S] = quantize(v)
        else:
            out[k] = (v if not half or not v.is_floating_point() else v.half() if v.numel() > KEEP32 else v.float()).contiguous().clone()
    return out


def unpack(packed, dtype=torch.float32, others=torch.float32, empty=False):
    """the state dict of a packed one: the 8-bit weights in `dtype`, the other float tensors in `others` (None = as they are stored).
    empty: zeros that take no memory in the place of the 8-bit weights, for a module that gets them from use_8bit right after"""
    out = {}
    for k, v in packed.items():
        if k.endswith(Q):
            out[k[:-len(Q)]] = torch.zeros(1, 1, dtype=dtype).expand(v.shape) if empty else (v.float() * packed[k[:-len(Q)] + S][:, None]).to(dtype)
        elif not k.endswith(S):
            out[k] = v.to(others) if others is not None and v.is_floating_point() else v
    return out


def linear_names(module, prefix=''):
    """names of the weights of all linear layers of a module"""
    return {f'{prefix}{n}.weight' if n else f'{prefix}weight' for n, m in module.named_modules() if isinstance(m, nn.Linear)}


class Linear8(nn.Module):
    """nn.Linear on 8-bit weights, for the CPU: the weights are the stored ones, the input is quantized at every call"""
    def __init__(self, q, scale, bias=None):
        super().__init__()
        w = torch._make_per_channel_quantized_tensor(q.contiguous(), scale.double(), torch.zeros(len(scale), dtype=torch.long), 0)
        self.packed = torch.ops.quantized.linear_prepack(w, None if bias is None else bias.float().contiguous())
        self.out_features, self.in_features = q.shape

    def forward(self, x):
        return torch.ops.quantized.linear_dynamic(x.float(), self.packed, reduce_range=True)

    def extra_repr(self):
        return f'{self.in_features}, {self.out_features}, 8 bits'


class Embedding8(nn.Module):
    """nn.Embedding on 8-bit weights: a row is expanded when it is looked up"""
    def __init__(self, q, scale):
        super().__init__()
        self.register_buffer('q', q); self.register_buffer('scale', scale); self.dtype = torch.bfloat16

    def forward(self, ids):
        return (self.q[ids].float() * self.scale[ids][..., None]).to(self.dtype)


def use_8bit(module, packed, prefix=''):
    """replace the linear layers of `module` whose weights are in `packed` by Linear8; every one of `packed` must be used"""
    n = 0
    for name, m in list(module.named_modules()):
        for child, layer in list(m.named_children()):
            key = f'{prefix}{name}.{child}.weight' if name else f'{prefix}{child}.weight'
            if isinstance(layer, nn.Linear) and key + Q in packed:
                setattr(m, child, Linear8(packed[key + Q], packed[key + S], layer.bias)); n += 1
    assert n == sum(k.endswith(Q) for k in packed), f'{n} of the 8-bit weights have a layer'


# ---------------------------------------------------------------- text encoder
class StateMap(nn.Module):
    """in the place of the encoder's last norm: output of the last kept block -> state of the full encoder"""
    def __init__(self, weight, bias):
        super().__init__()
        self.weight, self.bias = nn.Parameter(weight, requires_grad=False), nn.Parameter(bias, requires_grad=False)

    def forward(self, x):
        return F.linear(x.to(self.weight.dtype), self.weight, self.bias)


class StyleMap(nn.Module):
    """style vectors [.., 2, W] of a description (mean and last state of its block) from the shortened encoder -> those of the full one.
    The last state belongs to the token that closes the block, always the same one: StateMap, fitted on all tokens, gets it wrong, and
    descriptions of women then came out as men's voices.  Low rank: up(down(x)) + bias on the two vectors side by side."""
    def __init__(self, down, up, bias):
        super().__init__()
        self.down, self.up, self.bias = (nn.Parameter(x, requires_grad=False) for x in (down, up, bias))

    def forward(self, x):
        return F.linear(F.linear(x.flatten(-2).to(self.down.dtype), self.down), self.up, self.bias).reshape(x.shape)


def text_names(model):
    """the weights of the text encoder that are stored in 8 bits"""
    return linear_names(model, 'model.') | {'model.embed_tokens.weight'}


def load_text_encoder(folder, device='cpu'):
    """a small text encoder (build_small.py) -> (object whose .model gives the states and .style maps the style vectors,
    tokenizer), as checkpoint_adapter.load_release"""
    from types import SimpleNamespace
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    folder = Path(folder).resolve(); dev = torch.device(device); layers = config(folder)['layers']
    cls = get_class_from_dynamic_module('modeling_barbet.BarbetForCausalLM', str(folder), local_files_only=True)
    cfg = cls.config_class.from_pretrained(folder, local_files_only=True); packed = load_file(str(folder / 'model.safetensors'))
    with torch.device('meta'):
        model = cls(cfg).model
    model.layers = model.layers[:layers]; model.norm = StateMap(packed.pop('map.weight').float(), packed.pop('map.bias').float())
    model.embed_tokens = Embedding8(packed.pop('model.embed_tokens.weight' + Q), packed.pop('model.embed_tokens.weight' + S))
    style = StyleMap(*(packed.pop(f'style.{n}').float() for n in ('down', 'up', 'bias')))
    state = {k[len('model.'):]: v for k, v in unpack(packed, torch.bfloat16, None).items()}
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    assert not unexpected and all(k.startswith(('norm.', 'embed_tokens.')) for k in missing), (missing, unexpected)
    model = model.to(dev).eval().requires_grad_(False)
    return SimpleNamespace(model=model, style=style.to(dev)), Tokenizer.from_file(str(folder / 'tokenizer.json'))


def save_styles(path, styles):
    """{description: style vectors [1,2,W]} -> file"""
    from safetensors.torch import save_file
    save_file({str(i): v.float().contiguous().clone() for i, v in enumerate(styles.values())}, str(path), metadata={'descriptions': json.dumps(list(styles), ensure_ascii=False)})


def load_styles(path):
    from safetensors import safe_open
    if not Path(path).exists():
        return {}
    with safe_open(str(path), 'pt') as f:
        return {d: f.get_tensor(str(i)) for i, d in enumerate(json.loads(f.metadata()['descriptions']))}


# ---------------------------------------------------------------- acoustic VAE
def load_semvae(path, device='cpu'):
    """codec32_semantic_vae.safetensors of a small bundle -> SemVAE, as semvae.load_semvae"""
    from safetensors import safe_open
    from semvae import SemVAE
    with safe_open(str(path), 'pt') as f:
        a = json.loads(f.metadata()['args']); packed = {k: f.get_tensor(k) for k in f.keys()}
    g = SemVAE(a['latent_dim'], a['enc_dim'], a['dim'], a['inter'], a['n50'], a['n100'], a.get('window', 'centered-past'))
    cpu = torch.device(device).type == 'cpu'; g.load_state_dict(unpack(packed, empty=cpu))
    if cpu:
        use_8bit(g, packed)
    return g.to(device).eval().requires_grad_(False)

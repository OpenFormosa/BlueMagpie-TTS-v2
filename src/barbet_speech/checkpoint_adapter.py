"""Strict adapter around the *published* Barbet runtime, without global casts.

No replacement LM is created when checkpoint assets/dependencies are missing.
Header validation is an architecture/precision audit, not execution evidence.
"""
from __future__ import annotations

from collections import Counter
from fnmatch import fnmatch
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import sys
import urllib.request

import torch
from torch import nn

MODEL_ID = 'OpenFormosa/barbet-1b-structured-sft'
REVISION = 'v0.1.1'
RESOLVED_COMMIT = '25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521'
RELEASE_MANIFEST_SHA256 = '717e92c39348fba02b3e2610deee508ab8c0f946cf9ef23bd44da1fcc2293094'
EXPECTED_CONFIG = dict(num_hidden_layers=29, hidden_size=1536, intermediate_size=5120,
    num_attention_heads=16, num_key_value_heads=2, head_dim=128, vocab_size=114944,
    max_position_embeddings=1048576, rope_theta=10000000, rope_scaling=None,
    global_attention_layers=[i for i in range(29) if i % 4 != 3],
    mamba_layers=list(range(3, 28, 4)), tie_word_embeddings=True, mtp_enabled=False)
EXPECTED_CENSUS = {'BF16': 1118798760, 'F32': 336}
FP32_NAMES = frozenset(f'model.layers.{i}.mixer.{name}'
    for i in range(3, 28, 4) for name in ('A_log', 'D'))
RUNTIME_FILES = ('configuration_barbet.py', 'modeling_barbet.py', 'megatron_long_context.py', 'load_barbet.py')
TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                   'added_tokens.json', 'vocab.json', 'merges.txt', 'chat_template.jinja')


class MissingBarbetAsset(RuntimeError):
    pass


class ReleaseMismatch(ValueError):
    pass


def validate_config(config: dict) -> dict:
    differences = {k: {'expected': v, 'actual': config.get(k)} for k, v in EXPECTED_CONFIG.items()
                   if k not in config or config[k] != v}
    if differences:
        raise ReleaseMismatch('Barbet release configuration differs: ' + json.dumps(differences))
    return config


def safetensors_header(path: str | Path) -> dict:
    with Path(path).open('rb') as f:
        size_bytes = f.read(8)
        if len(size_bytes) != 8:
            raise ReleaseMismatch('Truncated safetensors size')
        size = struct.unpack('<Q', size_bytes)[0]
        if size > 16 * 1024 * 1024:
            raise ReleaseMismatch('Unsafe safetensors header size')
        return json.loads(f.read(size))


def expected_weight_shapes() -> dict[str, list[int]]:
    """All native released parameter names/shapes; LM-head is the sole alias."""
    shapes = {'model.embed_tokens.weight': [114944, 1536], 'model.norm.weight': [1536]}
    for i in range(29):
        p = f'model.layers.{i}.'
        shapes.update({p+'input_layernorm.weight':[1536], p+'post_attention_layernorm.weight':[1536],
            p+'mlp.gate_proj.weight':[5120,1536], p+'mlp.up_proj.weight':[5120,1536],
            p+'mlp.down_proj.weight':[1536,5120]})
        if i % 4 != 3:
            shapes.update({p+'mixer.q_proj.weight':[2048,1536],p+'mixer.k_proj.weight':[256,1536],
                p+'mixer.v_proj.weight':[256,1536],p+'mixer.o_proj.weight':[1536,2048],
                p+'mixer.q_norm.weight':[128],p+'mixer.k_norm.weight':[128]})
        else:
            shapes.update({p+'mixer.in_proj_z.weight':[3072,1536],p+'mixer.in_proj_x.weight':[3072,1536],
                p+'mixer.in_proj_b.weight':[128,1536],p+'mixer.in_proj_c.weight':[128,1536],
                p+'mixer.in_proj_dt.weight':[24,1536],p+'mixer.out_proj.weight':[1536,3072],
                p+'mixer.norm.weight':[3072],p+'mixer.dt_bias':[24],p+'mixer.A_log':[24],p+'mixer.D':[24]})
            for n, s in [('x',3072),('b',128),('c',128)]:
                shapes[p+f'mixer.conv_{n}.weight']=[s,1,4]
                shapes[p+f'mixer.conv_{n}.bias']=[s]
    return shapes


def validate_weight_header(header: dict) -> dict:
    tensors = {k: v for k,v in header.items() if k != '__metadata__'}
    expected = expected_weight_shapes()
    missing, unexpected = sorted(expected.keys()-tensors.keys()), sorted(tensors.keys()-expected.keys())
    if missing or unexpected:
        raise ReleaseMismatch(f'Weight mapping mismatch: missing={missing}, unexpected={unexpected}')
    census: Counter = Counter()
    for name, item in tensors.items():
        dtype = 'F32' if name in FP32_NAMES else 'BF16'
        if item['shape'] != expected[name] or item['dtype'] != dtype:
            raise ReleaseMismatch(f'Weight shape/precision mismatch for {name}: {item}')
        census[item['dtype']] += math.prod(item['shape'])
    if dict(census) != EXPECTED_CENSUS:
        raise ReleaseMismatch(f'Dtype census mismatch: {dict(census)}')
    return {'tensor_count':len(tensors), 'dtype_census':dict(census),
            'unique_parameters':sum(census.values()), 'mapping':{k:k for k in sorted(tensors)},
            'aliases':{'lm_head.weight':'model.embed_tokens.weight'}}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_release(folder: str | Path, require_weights: bool = False) -> dict:
    folder = Path(folder)
    essential = ['config.json','release_manifest.json','resolved_commit.txt']
    if require_weights:
        essential += list(RUNTIME_FILES) + list(TOKENIZER_FILES) + ['model.safetensors']
    missing = [name for name in essential if not (folder/name).is_file()]
    if missing:
        raise MissingBarbetAsset(f'Missing pinned Barbet assets: {missing}')
    commit = (folder/'resolved_commit.txt').read_text().strip()
    if commit != RESOLVED_COMMIT:
        raise ReleaseMismatch(f'Revision expected {RESOLVED_COMMIT}; got {commit}')
    config = validate_config(json.loads((folder/'config.json').read_text()))
    if _sha256(folder/'release_manifest.json') != RELEASE_MANIFEST_SHA256:
        raise ReleaseMismatch('Pinned release manifest SHA-256 mismatch')
    manifest = json.loads((folder/'release_manifest.json').read_text())
    if manifest.get('repo_id') != MODEL_ID or manifest.get('version') != REVISION:
        raise ReleaseMismatch('Release model ID/version mismatch')
    verified = []
    for name, spec in manifest['files'].items():
        path = folder/name
        if path.is_file():
            if path.stat().st_size != spec['bytes'] or _sha256(path) != spec['sha256']:
                raise ReleaseMismatch(f'Release file hash mismatch: {name}')
            verified.append(name)
    if (folder/'model.safetensors').exists():
        header = safetensors_header(folder/'model.safetensors')
        weights = 'full_file_hash_verified'
    elif (folder/'weight_header.json').exists():
        header = json.loads((folder/'weight_header.json').read_text())
        weights = 'remote_header_only_not_weight_payload_verified'
    else:
        raise MissingBarbetAsset('Need model.safetensors or weight_header.json for precision/name audit')
    return {'model_id':MODEL_ID,'revision':REVISION,'resolved_commit':commit,'config':config,
            'verified_files':verified,'weight_evidence':weights,**validate_weight_header(header)}


def load_release(folder: str | Path, device: str = 'cpu'):
    """Execute the verified upstream loader, preserving mixed export precision."""
    validate_release(folder, require_weights=True)
    absent = [m for m in ('transformers','safetensors','tokenizers') if importlib.util.find_spec(m) is None]
    if absent:
        raise MissingBarbetAsset(f'Install pinned Barbet optional dependencies on experiment host: {absent}')
    file = Path(folder).resolve()/'load_barbet.py'
    spec = importlib.util.spec_from_file_location('_barbet_verified_loader', file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model, tokenizer = module.load_barbet(file.parent, device=device)
    assert_tied(model)
    return model, tokenizer


def assert_tied(model: nn.Module) -> None:
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise ReleaseMismatch('Embedding and LM-head are not tied')


def precision_manifest(model: nn.Module) -> dict:
    return {name:{'dtype':str(p.dtype),'shape':list(p.shape)} for name,p in model.named_parameters()}


def configure_trainability(model: nn.Module, policy: str = 'frozen', *,
                           patterns: tuple[str,...] = (), fp32_mamba_trainable: bool = False) -> list[str]:
    """Call after upstream frozen loader. Exact parameter allowlist feeds optimizer."""
    if policy not in ('frozen','selected','full'):
        raise ValueError('policy must be frozen, selected, or full')
    if policy == 'selected' and not patterns:
        raise ValueError('selected policy requires explicit parameter patterns')
    names = []
    for name,p in model.named_parameters():
        train = policy == 'full' or (policy == 'selected' and any(fnmatch(name,s) for s in patterns))
        if name in FP32_NAMES:
            if p.dtype != torch.float32:
                raise ReleaseMismatch(f'FP32 Mamba parameter lost precision: {name}')
            train = train and fp32_mamba_trainable
        p.requires_grad_(train)
        if train:
            names.append(name)
    if policy != 'frozen' and not names:
        raise ValueError('Train policy matched no parameters')
    model.train(bool(names))
    return names


def optimizer_groups(model: nn.Module, lr: float, weight_decay: float = 0.01) -> list[dict]:
    groups = {True:[],False:[]}
    for name,p in model.named_parameters():  # torch deduplicates the tied head
        if p.requires_grad:
            groups[p.ndim >= 2 and name not in FP32_NAMES].append(p)
    return [{'params':params,'lr':lr,'weight_decay':weight_decay if decay else 0.0}
            for decay,params in groups.items() if params]


def training_precision_policy(model: nn.Module, policy: str = 'preserve_export') -> dict:
    """Explicit per-parameter master promotion; never downcasts original FP32s."""
    before = precision_manifest(model)
    if policy == 'preserve_release':
        policy = 'preserve_export'
    if policy not in ('preserve_export','fp32_master'):
        raise ValueError('Unknown precision policy')
    if policy == 'fp32_master':
        with torch.no_grad():
            for _,p in model.named_parameters():
                if p.is_floating_point() and p.dtype != torch.float32:
                    p.data = p.data.to(torch.float32)
    return {'policy':policy,'release_precision':before,'training_precision':precision_manifest(model)}


def export_precision_state(model: nn.Module, manifest: dict) -> dict[str,torch.Tensor]:
    state = {}
    actual = dict(model.named_parameters())
    if actual.keys() != manifest.keys():
        raise ReleaseMismatch('Precision manifest does not cover exact parameter names')
    for name,p in actual.items():
        if list(p.shape) != manifest[name]['shape']:
            raise ReleaseMismatch(f'Shape changed at {name}')
        dtype = getattr(torch,manifest[name]['dtype'].removeprefix('torch.'))
        if name in FP32_NAMES and (dtype != torch.float32 or p.dtype != torch.float32):
            raise ReleaseMismatch(f'FP32 Mamba precision lost: {name}')
        state[name] = p.detach().to(device='cpu',dtype=dtype).clone()
    return state


def answer_only_labels(input_ids: torch.Tensor, answer_starts: torch.Tensor,
                       lengths: torch.Tensor) -> torch.Tensor:
    if input_ids.ndim != 2 or answer_starts.shape != lengths.shape or lengths.shape != input_ids.shape[:1]:
        raise ValueError('Expect IDs [B,T], starts/lengths [B]')
    if ((answer_starts < 0) | (lengths > input_ids.shape[1]) | (answer_starts >= lengths)).any():
        raise ValueError('Each sequence must contain a nonempty answer within its valid range')
    positions = torch.arange(input_ids.shape[1],device=input_ids.device)[None]
    return input_ids.masked_fill((positions<answer_starts[:,None])|(positions>=lengths[:,None]),-100)


def tokenize_chat_answer(tokenizer, messages: list[dict], folder: str | Path) -> dict:
    """Original verified chat template, final assistant answer-only supervision."""
    if len(messages)<2 or messages[-1].get('role') != 'assistant':
        raise ValueError('SFT example needs context and a final assistant answer')
    for message in messages:
        if set(message) != {'role','content'} or message['role'] not in ('system','user','assistant') or not isinstance(message['content'],str):
            raise ValueError('Invalid role/content message')
    path = Path(folder)/'chat_template.jinja'
    if _sha256(path) != '479cc1312a0870e3e20ffe97f834ba64b4237b28ac326983ffddbb37f14453df':
        raise ReleaseMismatch('Original chat template changed')
    from jinja2 import Environment, StrictUndefined
    template = Environment(undefined=StrictUndefined).from_string(path.read_text())
    kwargs = dict(bos_token='<s>',eos_token='</s>')
    text = template.render(messages=messages,add_generation_prompt=False,**kwargs)
    prefix = template.render(messages=messages[:-1],add_generation_prompt=True,**kwargs)
    if not text.startswith(prefix):
        raise ReleaseMismatch('Answer prefix does not match full original chat template')
    enc = tokenizer.encode(text,add_special_tokens=False)
    ids = torch.tensor(enc.ids,dtype=torch.long)
    labels = ids.clone()
    for i,(start,end) in enumerate(enc.offsets):
        if start < len(prefix) or end <= start:
            labels[i] = -100
    if not (labels != -100).any():
        raise ValueError('No answer tokens remain after template masking')
    return {'input_ids':ids,'labels':labels,'text':text,'serializer_version':'barbet-chat-v0.1.1'}


def download_release(folder: str | Path, *, include_weights: bool = False,
                     max_download_gb: float = 10.0) -> dict:
    """Explicit experiment-host asset preparation, bounded and pinned.

    Default fetches small metadata/runtime/tokenizer plus remote tensor header.
    Full tensor payload requires include_weights=True. Existing hash-matching
    files are reused; partial files use .partial and are never treated complete.
    """
    if not math.isfinite(max_download_gb) or max_download_gb<=0:
        raise ValueError('Download budget must be finite and positive')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    budget=int(max_download_gb*1e9);downloaded=0
    base=f'https://huggingface.co/{MODEL_ID}/resolve/{RESOLVED_COMMIT}/'

    def read_bounded(url: str, *, limit: int, range_header: str | None = None) -> bytes:
        nonlocal downloaded
        request=urllib.request.Request(url,headers={'Range':range_header} if range_header else {})
        with urllib.request.urlopen(request,timeout=30) as response:
            if range_header and response.status!=206:
                raise ReleaseMismatch('Server ignored Range; refusing unbounded weight download')
            data=response.read(min(limit,budget-downloaded)+1)
        downloaded+=len(data)
        if len(data)>limit or downloaded>budget:
            raise ValueError('Download exceeds resource budget')
        return data

    manifest_data=read_bounded(base+'release_manifest.json',limit=1024*1024)
    if hashlib.sha256(manifest_data).hexdigest()!=RELEASE_MANIFEST_SHA256:
        raise ReleaseMismatch('Pinned remote release manifest mismatch')
    manifest=json.loads(manifest_data)
    selected=('config.json',)+RUNTIME_FILES+TOKENIZER_FILES+('LICENSE','NOTICE','NOTICE.md','LICENSE_DATA.md','requirements-inference.txt','generation_config.json')
    if include_weights:selected+=('model.safetensors',)
    required=sum(manifest['files'][n]['bytes'] for n in selected
                 if not (folder/n).is_file() or _sha256(folder/n)!=manifest['files'][n]['sha256'])
    if required+downloaded+65536>budget:
        raise ValueError(f'Selected assets need approximately {required} bytes, budget={budget}')
    (folder/'release_manifest.json').write_bytes(manifest_data)
    for name in selected:
        spec=manifest['files'][name];path=folder/name
        if path.is_file() and path.stat().st_size==spec['bytes'] and _sha256(path)==spec['sha256']:
            continue
        tmp=path.with_name(path.name+'.partial');digest=hashlib.sha256();size=0
        try:
            with urllib.request.urlopen(base+name,timeout=30) as response, tmp.open('wb') as f:
                while True:
                    data=response.read(4*1024*1024)
                    if not data:break
                    downloaded+=len(data);size+=len(data)
                    if downloaded>budget or size>spec['bytes']:
                        raise ValueError('Asset exceeded declared size or download budget')
                    digest.update(data);f.write(data)
            if size!=spec['bytes'] or digest.hexdigest()!=spec['sha256']:
                raise ReleaseMismatch(f'Download verification failed: {name}')
            tmp.replace(path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    if not include_weights:
        data=read_bounded(base+'model.safetensors?range_size=1',limit=8,range_header='bytes=0-7')
        if len(data)!=8:raise ReleaseMismatch('Truncated remote header size')
        size=struct.unpack('<Q',data)[0]
        if size>16*1024*1024:raise ReleaseMismatch('Unsafe remote tensor header size')
        data=read_bounded(base+'model.safetensors?range_header=1',limit=size,range_header=f'bytes=8-{size+7}')
        header=json.loads(data);validate_weight_header(header)
        (folder/'weight_header.json').write_text(json.dumps(header,indent=2))
    (folder/'resolved_commit.txt').write_text(RESOLVED_COMMIT+'\n')
    report=validate_release(folder,require_weights=include_weights)
    report['downloaded_bytes']=downloaded
    return report


def audit_loaded_release(model: nn.Module) -> dict:
    """Verify full instantiated native parameter names, precision, and alias pointer."""
    validate_config(model.config.to_dict())
    assert_tied(model)
    header={name:{'shape':list(p.shape),'dtype':{torch.bfloat16:'BF16',torch.float32:'F32'}.get(p.dtype,str(p.dtype))}
            for name,p in model.named_parameters()}
    return {**validate_weight_header(header),'tie_pointer_verified':True,
            'training':model.training,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}


def _original_fp32_values(base_release: Path) -> dict[str,torch.Tensor]:
    """Read only the 336 original FP32 values, without another whole-model load."""
    path=base_release/'model.safetensors'
    if not path.is_file():
        raise MissingBarbetAsset('Overlay export needs original full safetensors to verify frozen FP32 Mamba values')
    header=safetensors_header(path)
    with path.open('rb') as f:
        header_bytes=struct.unpack('<Q',f.read(8))[0]
        output={}
        for name in sorted(FP32_NAMES):
            spec=header[name]
            if spec['dtype']!='F32':raise ReleaseMismatch(f'Original FP32 source mismatch: {name}')
            start,end=spec['data_offsets'];f.seek(8+header_bytes+start)
            raw=f.read(end-start)
            if len(raw)!=end-start:raise ReleaseMismatch(f'Truncated original FP32 values: {name}')
            output[name]=torch.frombuffer(bytearray(raw),dtype=torch.float32).clone().reshape(spec['shape'])
    return output


def _overlay_state_from_training(state: dict, metadata: dict,
                                 original_fp32: dict[str,torch.Tensor]) -> tuple[dict,dict]:
    """Convert only once from explicit training master precision to native export."""
    if metadata.get('stage')!='score_sft':
        raise ReleaseMismatch('Native text overlay export requires a score_sft checkpoint')
    if metadata.get('revisions',{}).get('barbet')!=RESOLVED_COMMIT:
        raise ReleaseMismatch('Training checkpoint base Barbet revision differs')
    policy=metadata.get('revisions',{}).get('precision')
    if policy not in ('preserve_release','preserve_export','fp32_master'):
        raise ReleaseMismatch('Training checkpoint lacks a supported explicit Barbet precision policy')
    native={name.removeprefix('barbet.'):tensor for name,tensor in state.items() if name.startswith('barbet.')}
    alias=native.pop('lm_head.weight',None)
    expected=expected_weight_shapes()
    if native.keys()!=expected.keys():
        raise ReleaseMismatch(f'Training overlay name mismatch: missing={sorted(expected.keys()-native.keys())}, unexpected={sorted(native.keys()-expected.keys())}')
    embedding=native['model.embed_tokens.weight']
    if alias is None or alias.shape!=embedding.shape or alias.dtype!=embedding.dtype or not torch.equal(alias,embedding):
        raise ReleaseMismatch('Training checkpoint LM-head alias differs from tied embedding')
    precision=metadata.get('precision_manifest',{})
    output={};training_precision={}
    if set(original_fp32)!=set(FP32_NAMES):
        raise ReleaseMismatch('Original FP32 manifest does not cover all protected Mamba parameters')
    for name,tensor in native.items():
        if not isinstance(tensor,torch.Tensor) or list(tensor.shape)!=expected[name]:
            raise ReleaseMismatch(f'Training tensor shape/type mismatch: {name}')
        if precision.get('barbet.'+name)!=str(tensor.dtype):
            raise ReleaseMismatch(f'Training precision manifest mismatch: {name}')
        if not torch.isfinite(tensor).all():
            raise ReleaseMismatch(f'Nonfinite overlay parameter: {name}')
        if name in FP32_NAMES:
            if tensor.dtype!=torch.float32:
                raise ReleaseMismatch(f'Protected FP32 Mamba parameter was quantized: {name}')
            if not torch.equal(tensor.detach().cpu(),original_fp32[name]):
                raise ReleaseMismatch(f'Frozen FP32 Mamba parameter changed in score_sft: {name}')
            dtype=torch.float32
        else:
            expected_training_dtype=torch.float32 if policy=='fp32_master' else torch.bfloat16
            if tensor.dtype!=expected_training_dtype:
                raise ReleaseMismatch(f'{policy} training dtype mismatch for {name}: {tensor.dtype}')
            dtype=torch.bfloat16
        training_precision[name]=str(tensor.dtype)
        # Copy independent contiguous tensors. The alias is added by the loader,
        # so deployment does not store a duplicate 176M embedding tensor.
        output[name]=tensor.detach().to(device='cpu',dtype=dtype).contiguous().clone()
    validate_weight_header({name:{'shape':list(value.shape),'dtype':'F32' if value.dtype==torch.float32 else 'BF16'}
                            for name,value in output.items()})
    return output,{'training_policy':policy,'training_dtype_by_name':training_precision,
        'export_dtype_by_name':{name:str(value.dtype) for name,value in output.items()},
        'original_fp32_values_verified_unchanged':True,
        'aliases':{'lm_head.weight':'model.embed_tokens.weight'}}


def export_overlay_state(state: dict, metadata: dict, output: str | Path, *,
                         base_release: str | Path | None = None,
                         source_checkpoint_digest: str | None = None) -> Path:
    """Export a consolidated official state-dict API result as a native overlay.

    FSDP callers must obtain full_state_dict with PyTorch's supported APIs before
    invoking this function on rank zero; this function never concatenates shards.
    """
    import os
    import shutil
    import tempfile
    base=base_release or metadata.get('model_config',{}).get('config',{}).get('barbet',{}).get('checkpoint_path')
    if not base:raise MissingBarbetAsset('Training metadata has no original Barbet checkpoint_path; supply base_release')
    base=Path(base)
    audit=validate_release(base,require_weights=True)
    original_fp32=_original_fp32_values(base)
    tensors,precision=_overlay_state_from_training(state,metadata,original_fp32)
    dest=Path(output)
    if dest.exists():raise FileExistsError('Overlay output must not already exist')
    dest.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix=dest.name+'.incomplete-',dir=dest.parent))
    try:
        runtime=temporary/'base_runtime';runtime.mkdir()
        files=('config.json','release_manifest.json','resolved_commit.txt','LICENSE','NOTICE','NOTICE.md',
               'generation_config.json','requirements-inference.txt')+RUNTIME_FILES+TOKENIZER_FILES
        for name in files:
            if not (base/name).is_file():raise MissingBarbetAsset(f'Original runtime/tokenizer file missing: {name}')
            shutil.copyfile(base/name,runtime/name)
        if (base/'LICENSE_DATA.md').exists():shutil.copyfile(base/'LICENSE_DATA.md',runtime/'LICENSE_DATA.md')
        (runtime/'weight_header.json').write_text(json.dumps(safetensors_header(base/'model.safetensors'),indent=2))
        torch.save(tensors,temporary/'overlay.pt')
        payload_hash=_sha256(temporary/'overlay.pt')
        clean={'schema_version':1,'artifact_kind':'barbet_training_overlay','stage':'score_sft',
            'model_id':MODEL_ID,'source_revision':REVISION,'source_commit':RESOLVED_COMMIT,
            'source_release_manifest_sha256':RELEASE_MANIFEST_SHA256,
            'source_base_weights_sha256':json.loads((base/'release_manifest.json').read_text())['files']['model.safetensors']['sha256'],
            'source_checkpoint_digest':source_checkpoint_digest,'source_config_hash':metadata.get('config_hash'),
            'source_training_step':metadata.get('global_step'),'precision':precision,
            'unique_parameters':audit['unique_parameters'],'tensor_count':audit['tensor_count'],
            'dtype_census':audit['dtype_census'],'sha256':payload_hash,
            'overlay_revision':payload_hash,'base_runtime':'base_runtime',
            'tokenizer_revision':_sha256(runtime/'tokenizer.json'),
            'runtime_files_sha256':{str(p.relative_to(runtime)):_sha256(p) for p in sorted(runtime.iterdir()) if p.is_file()},
            'semantics_verified':False,'scope':'trained native text weights over immutable original runtime/tokenizer; no speech quality claim'}
        (temporary/'overlay.json').write_text(json.dumps(clean,indent=2,sort_keys=True))
        checks={str(p.relative_to(temporary)):_sha256(p) for p in temporary.rglob('*') if p.is_file()}
        (temporary/'COMPLETE.json').write_text(json.dumps(checks,indent=2,sort_keys=True))
        os.replace(temporary,dest)
    except Exception:
        shutil.rmtree(temporary)
        raise
    return dest


def export_training_overlay(checkpoint: str | Path, output: str | Path, *,
                            base_release: str | Path | None = None) -> Path:
    """Export actual score_sft training state; base files stay byte-for-byte intact."""
    from .training.checkpointing import validate_checkpoint
    path,metadata=validate_checkpoint(checkpoint)
    if metadata.get('stage')!='score_sft':
        raise ReleaseMismatch('Only score_sft training checkpoints contain native text overlays')
    if metadata.get('strategy')=='fsdp2':
        raise ValueError('Use torchrun + official get_model_state_dict(full_state_dict=True,cpu_offload=True), then export_overlay_state on rank zero')
    checks=json.loads((path/'COMPLETE.json').read_text())
    if 'weights.pt' not in checks:
        raise ReleaseMismatch('Checkpoint COMPLETE manifest omits trained weights')
    saved=torch.load(path/'weights.pt',map_location='cpu',weights_only=True,mmap=True)
    if not isinstance(saved,dict) or 'model' not in saved:
        raise ReleaseMismatch('Training checkpoint has no model state')
    return export_overlay_state(saved['model'],metadata,output,base_release=base_release,
                                source_checkpoint_digest=_sha256(path/'COMPLETE.json'))


def _validated_overlay(overlay: str | Path) -> tuple[Path,dict,dict]:
    folder=Path(overlay)
    marker=folder/'COMPLETE.json'
    if not marker.is_file():raise ReleaseMismatch('Overlay COMPLETE.json missing')
    checks=json.loads(marker.read_text())
    required={'overlay.json','overlay.pt','base_runtime/config.json','base_runtime/release_manifest.json',
        'base_runtime/resolved_commit.txt','base_runtime/weight_header.json'}
    required.update('base_runtime/'+name for name in RUNTIME_FILES+TOKENIZER_FILES)
    if not required.issubset(checks):raise ReleaseMismatch('Overlay integrity manifest omits required payload/runtime/tokenizer files')
    for name,digest in checks.items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file() or _sha256(path)!=digest:
            raise ReleaseMismatch(f'Overlay integrity failure: {name}')
    meta=json.loads((folder/'overlay.json').read_text())
    expected={'schema_version':1,'artifact_kind':'barbet_training_overlay','stage':'score_sft',
        'model_id':MODEL_ID,'source_revision':REVISION,'source_commit':RESOLVED_COMMIT,
        'source_release_manifest_sha256':RELEASE_MANIFEST_SHA256,'base_runtime':'base_runtime'}
    if any(meta.get(k)!=v for k,v in expected.items()):raise ReleaseMismatch('Overlay immutable base/artifact contract mismatch')
    audit=validate_release(folder/'base_runtime')
    actual_runtime={str(p.relative_to(folder/'base_runtime')):_sha256(p) for p in (folder/'base_runtime').iterdir() if p.is_file()}
    if meta.get('runtime_files_sha256')!=actual_runtime:
        raise ReleaseMismatch('Overlay original runtime file manifest differs')
    release_manifest=json.loads((folder/'base_runtime/release_manifest.json').read_text())
    if meta.get('source_base_weights_sha256')!=release_manifest['files']['model.safetensors']['sha256']:
        raise ReleaseMismatch('Overlay original weight revision hash differs')
    if meta.get('tokenizer_revision')!=_sha256(folder/'base_runtime/tokenizer.json'):
        raise ReleaseMismatch('Overlay tokenizer revision mismatch')
    if meta.get('sha256')!=checks['overlay.pt'] or meta.get('overlay_revision')!=checks['overlay.pt']:
        raise ReleaseMismatch('Overlay payload revision/hash mismatch')
    if meta.get('dtype_census')!=audit['dtype_census'] or meta.get('tensor_count')!=audit['tensor_count']:
        raise ReleaseMismatch('Overlay precision census mismatch')
    state=torch.load(folder/'overlay.pt',map_location='cpu',weights_only=True,mmap=True)
    if not isinstance(state,dict) or any(not isinstance(v,torch.Tensor) for v in state.values()):
        raise ReleaseMismatch('Overlay payload must be a native tensor state dict')
    validate_weight_header({name:{'shape':list(tensor.shape),'dtype':{torch.bfloat16:'BF16',torch.float32:'F32'}.get(tensor.dtype,str(tensor.dtype))}
                           for name,tensor in state.items()})
    precision=meta.get('precision',{})
    if precision.get('training_policy') not in ('preserve_release','preserve_export','fp32_master') or precision.get('original_fp32_values_verified_unchanged') is not True:
        raise ReleaseMismatch('Overlay training precision/frozen Mamba evidence is invalid')
    if set(precision.get('export_dtype_by_name',{}))!=set(state) or set(precision.get('training_dtype_by_name',{}))!=set(state):
        raise ReleaseMismatch('Overlay precision manifest has missing or extra names')
    if precision.get('aliases')!={'lm_head.weight':'model.embed_tokens.weight'}:
        raise ReleaseMismatch('Overlay tied-weight alias declaration changed')
    for name,tensor in state.items():
        if precision.get('export_dtype_by_name',{}).get(name)!=str(tensor.dtype) or not torch.isfinite(tensor).all():
            raise ReleaseMismatch(f'Invalid overlay precision/nonfinite values: {name}')
    return folder,meta,state


def load_training_overlay(model: nn.Module, overlay: str | Path) -> dict:
    """Apply a verified trained overlay to the original just-loaded native model.

    Call before trainability or FP32-master promotion. Original FP32 Mamba values
    are checked before any mutation. Strict loading retains the original tied
    Parameter object, mode, and requires_grad flags.
    """
    _,meta,state=_validated_overlay(overlay)
    audit_loaded_release(model)
    existing=dict(model.named_parameters())
    for name in FP32_NAMES:
        if not torch.equal(existing[name].detach().cpu(),state[name]):
            raise ReleaseMismatch(f'Overlay changed frozen original FP32 Mamba parameter: {name}')
    # Preflight the exact complete state key set before calling mutating load.
    complete={**state,'lm_head.weight':state['model.embed_tokens.weight']}
    model_state=model.state_dict()
    if model_state.keys()!=complete.keys():
        raise ReleaseMismatch('Native model state_dict does not match overlay plus tied alias')
    for name,tensor in model_state.items():
        if tensor.shape!=complete[name].shape or tensor.dtype!=complete[name].dtype:
            raise ReleaseMismatch(f'Native model state dtype/shape mismatch: {name}')
    model.load_state_dict(complete,strict=True)
    model.lm_head.weight=model.model.embed_tokens.weight
    assert_tied(model)
    audit_loaded_release(model)
    model._barbet_overlay_revision=meta['overlay_revision']
    return meta

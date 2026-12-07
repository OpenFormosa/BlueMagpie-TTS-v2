"""Strict, versioned recipes. Paths are explicit and relative to the invocation cwd."""
from __future__ import annotations
from dataclasses import dataclass, field, fields, asdict, is_dataclass
from pathlib import Path
from typing import get_type_hints, get_origin, get_args, Union
import types
import hashlib
import json
import yaml

class ConfigurationError(ValueError):
    pass

@dataclass
class Execution:
    mode: str = 'smoke'
    allow_full_training: bool = False
    allow_external_upload: bool = False
    max_updates: int = 200
    max_wall_seconds: int = 1800
    max_download_gb: float = 10.0
    max_artifact_gb: float = 20.0

@dataclass
class Paths:
    data_manifest: str | None = None
    validation_manifest: str | None = None
    output_dir: str = 'artifacts/run'
    data_roots: list[str] = field(default_factory=list)
    latent_manifest: str | None = None
    shard_dir: str | None = None
    resume: str | None = None
    score_manifest: str | None = None

@dataclass
class Barbet:
    model_id: str = 'OpenFormosa/barbet-1b-structured-sft'
    revision: str = 'v0.1.1'
    resolved_commit: str | None = None
    runtime_path: str | None = None
    checkpoint_path: str | None = None
    overlay_path: str | None = None
    train_policy: str = 'frozen'
    preserve_fp32_mamba: bool = True
    precision_policy: str = 'preserve_release'
    conditioning: bool = True
    cached_states: str | None = None

@dataclass
class Codec:
    sample_rate: int = 48000
    latent_rate_hz: int = 50
    latent_dim: int = 128
    hop_samples: int = 960
    checkpoint: str | None = None
    width: int = 4
    depth: int = 1
    posterior_target: str = 'mean'
    ema_revision: str = 'none'
    normalization_path: str | None = None
    kl_weight: float = 0.0001
    kl_warmup_steps: int = 100
    free_bits: float = 0.0
    adversarial_weight: float = 0.05
    feature_weight: float = 1.0
    encoder_frame_end: bool = False
    decoder_upsample_mode: str = 'repeat'
    decoder_output_nonlinearity: str = 'tanh'
    deterministic_warmup_steps: int = 0
    posterior_noise_ramp_steps: int = 0
    waveform_l1_weight: float = 1.0
    spectral_rms_floor: float = 0.0
    mel_weight: float = 1.0
    encoder_downsample_mode: str = 'lowpass'
    weight_norm: bool = False
    zero_conv_bias: bool = False
    residual_gain_init: float = 1.0

@dataclass
class Control:
    rate_hz: int = 100
    quantization_policy: str = 'strict'
    frontend_revision: str = 'explicit-v1'
    alignment_revision: str = 'provided-v1'
    phone_vocabulary_revision: str = 'utf8-v1'
    dictionary_path: str | None = None
    tone_sandhi: bool = True
    microtiming: bool = True
    pressure: bool = True

@dataclass
class Flow:
    architecture: str = 'multiscale'
    parameter_target_m: float = 300.0
    width: int = 32
    depth: int = 2
    score_width: int = 32
    score_depth: int = 2
    teacher_nfe: int = 16
    student_nfe: int = 4
    chunk_frames: int = 32
    history_frames: int = 16
    history_injection_layer: int = 1
    checkpoint: str | None = None
    teacher_checkpoint: str | None = None

@dataclass
class Speaker:
    immutable_identity: bool = True
    verifier_checkpoint: str | None = None
    reference_manifest: str | None = None
    embedding_dim: int = 32
    width: int = 16
    depth: int = 2
    policy: str = 'fixed_reference'
    use_hidden_probe: bool = False
    calibration_path: str | None = None

@dataclass
class Distributed:
    strategy: str = 'single'
    auto_launch: bool = False
    backend: str = 'gloo'
    device: str = 'cpu'
    activation_checkpointing: bool = False
    bf16_compute: bool = False

@dataclass
class Training:
    batch_size: int = 2
    accumulation_steps: int = 1
    learning_rate: float = 0.001
    optimizer_betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    adapter_learning_rate: float = 0.0001
    weight_decay: float = 0.0
    warmup_steps: int = 0
    gradient_clip: float = 1.0
    ema_decay: float = 0.99
    save_every: int = 10
    fixed_batch: bool = False
    held_noise: bool = False
    oom_retries: int = 0
    retention_manifest: str | None = None
    paired_control_manifest: str | None = None
    max_audio_seconds: float = 30.0
    max_tokens: int = 4096
    max_length_samples: int = 1440000
    max_memory_bytes: int = 1073741824
    num_threads: int = 1

@dataclass
class Data:
    target_sample_rate: int = 48000
    shard_size: int = 32
    retries: int = 1
    cache_dir: str = 'artifacts/cache'
    source_revision: str = 'unconfigured'
    split_revision: str = 'unconfigured'

@dataclass
class Evaluation:
    evidence_manifest: str | None = None
    bootstrap_draws: int = 200
    max_candidates: int = 1
    reference_policy: str = 'different_utterance'

@dataclass
class Inference:
    mode: str = 'quality_locked'
    planning_mode: str = 'hierarchical_or_retrieval'
    sampler: str = 'euler'
    steps: int = 4
    guidance: float = 1.0
    allow_unverified_fixture: bool = False
    max_retries: int = 2
    max_context_tokens: int = 8192
    memory_budget_gb: float = 8.0

@dataclass
class Config:
    project: str = 'bluemagpie-tts-v2'
    seed: int = 2026
    execution: Execution = field(default_factory=Execution)
    paths: Paths = field(default_factory=Paths)
    barbet: Barbet = field(default_factory=Barbet)
    codec: Codec = field(default_factory=Codec)
    control: Control = field(default_factory=Control)
    flow: Flow = field(default_factory=Flow)
    speaker: Speaker = field(default_factory=Speaker)
    distributed: Distributed = field(default_factory=Distributed)
    training: Training = field(default_factory=Training)
    data: Data = field(default_factory=Data)
    evaluation: Evaluation = field(default_factory=Evaluation)
    inference: Inference = field(default_factory=Inference)

    def validate(self):
        e, c, f, t = self.execution, self.codec, self.flow, self.training
        if e.mode not in {'smoke','full'}:
            raise ConfigurationError('execution.mode must be smoke or full')
        if e.mode == 'full' and not e.allow_full_training:
            raise ConfigurationError('full training requires allow_full_training=true')
        if e.allow_external_upload:
            raise ConfigurationError('external upload is not implemented or authorized by this framework')
        if self.barbet.model_id != 'OpenFormosa/barbet-1b-structured-sft':
            raise ConfigurationError('The Barbet checkpoint identity is fixed')
        if self.barbet.revision != 'v0.1.1' or self.barbet.resolved_commit not in {None,'25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521'}:
            raise ConfigurationError('Requested Barbet release differs from pinned v0.1.1 contract')
        if self.barbet.train_policy not in {'frozen','speech_adapters','full'}:
            raise ConfigurationError('Unsupported Barbet train_policy')
        if not self.speaker.immutable_identity:
            raise ConfigurationError('Identity immutability is mandatory')
        if not self.barbet.preserve_fp32_mamba:
            raise ConfigurationError('FP32 Mamba preservation is mandatory')
        if (c.sample_rate,c.latent_rate_hz,c.latent_dim,c.hop_samples) != (48000,50,128,960):
            raise ConfigurationError('AudioVAE contract is fixed: 48kHz, 50Hz x 128 dimensions, hop960')
        if self.control.rate_hz != 100 or self.control.quantization_policy not in {'strict','nearest'}:
            raise ConfigurationError('control must be 100Hz with strict or nearest quantization')
        if f.teacher_nfe < 2 or f.teacher_nfe % 2 or f.student_nfe < 1:
            raise ConfigurationError('Heun teacher requires even teacher_nfe >=2; Euler student_nfe >=1')
        if f.architecture != 'multiscale':
            raise ConfigurationError('The AcousticFlow architecture is multiscale')
        deployment = Path(c.checkpoint) / 'deployment.json' if c.checkpoint else None
        if deployment is not None and deployment.is_file():
            codec_meta = json.loads(deployment.read_text())
            declared_ema = codec_meta.get('ema_revision', 'none')
            if c.ema_revision != declared_ema:
                raise ConfigurationError('codec.ema_revision differs from the exported codec weights')
            if codec_meta.get('weight_variant') == 'ema' and declared_ema == 'none':
                raise ConfigurationError('EMA deployment has no explicit EMA revision')
            architecture = codec_meta.get('codec_config')
            if architecture is not None:
                for name in ('width', 'depth', 'latent_dim', 'hop_samples', 'sample_rate', 'latent_rate_hz'):
                    if architecture[name] != getattr(c, name):
                        raise ConfigurationError('Exported codec architecture differs: ' + name)
                legacy_defaults = {'encoder_frame_end':False,'encoder_downsample_mode':'lowpass',
                                   'decoder_upsample_mode':'repeat','decoder_output_nonlinearity':'tanh','weight_norm':False}
                for name, default in legacy_defaults.items():
                    if architecture.get(name,default) != getattr(c,name):
                        raise ConfigurationError('Exported codec numerical policy differs: ' + name)
        elif c.ema_revision != 'none':
            raise ConfigurationError('EMA latent targets require an explicitly exported EMA codec checkpoint')
        if c.posterior_target not in {'mean','sample'}:
            raise ConfigurationError('posterior_target must be mean or sample')
        if c.decoder_upsample_mode not in {'repeat','zero_insert','learned'}:
            raise ConfigurationError('Unknown codec decoder_upsample_mode')
        if c.decoder_output_nonlinearity not in {'tanh','softsign'}:
            raise ConfigurationError('Unknown codec decoder_output_nonlinearity')
        if c.deterministic_warmup_steps < 0 or c.posterior_noise_ramp_steps < 0:
            raise ConfigurationError('Codec posterior warmup and ramp must be nonnegative')
        import math
        if not math.isfinite(c.waveform_l1_weight) or c.waveform_l1_weight <= 0:
            raise ConfigurationError('Codec waveform_l1_weight must be finite and positive')
        if c.encoder_downsample_mode not in {'lowpass','learned'}:
            raise ConfigurationError('Unknown codec encoder_downsample_mode')
        if not math.isfinite(c.spectral_rms_floor) or c.spectral_rms_floor < 0:
            raise ConfigurationError('Codec spectral_rms_floor must be finite and nonnegative')
        if not math.isfinite(c.mel_weight) or c.mel_weight <= 0:
            raise ConfigurationError('Codec mel_weight must be finite and positive')
        if not math.isfinite(c.residual_gain_init) or not 0 < c.residual_gain_init <= 1:
            raise ConfigurationError('Codec residual_gain_init must be within(0,1]')
        if self.speaker.use_hidden_probe:
            raise ConfigurationError('Hidden identity probe is deferred; waveform verification remains required')
        if self.speaker.policy not in {'fixed_reference','pss'}:
            raise ConfigurationError('Unsupported speaker history policy')
        if f.history_frames < 1 or f.history_injection_layer not in {0,1}:
            raise ConfigurationError('history_frames >=1; injection layer switch 0=early,1=late')
        if self.distributed.strategy not in {'single','ddp','fsdp2'}:
            raise ConfigurationError('Unknown distributed strategy')
        if self.inference.mode not in {'quality_locked','live'} or self.inference.sampler not in {'euler','heun'}:
            raise ConfigurationError('Unknown inference mode or sampler')
        if self.inference.planning_mode not in {'native_full_context','hierarchical_or_retrieval'}:
            raise ConfigurationError('Unknown planning mode')
        for name, value in {'max_updates':e.max_updates,'max_wall_seconds':e.max_wall_seconds,'max_artifact_gb':e.max_artifact_gb,'batch_size':t.batch_size,'accumulation_steps':t.accumulation_steps,'chunk_frames':f.chunk_frames,'codec.width':c.width,'flow.width':f.width,'flow.depth':f.depth,'inference.steps':self.inference.steps}.items():
            if value <= 0:
                raise ConfigurationError(f'{name} must be positive')
        if t.oom_retries != 0:
            raise ConfigurationError('In-process OOM retry is not enabled; use oom_retries=0 and resume a complete checkpoint')
        if not 0 <= t.ema_decay < 1:
            raise ConfigurationError('ema_decay outside [0,1)')
        if len(t.optimizer_betas) != 2 or any(not math.isfinite(x) or not 0 <= x < 1 for x in t.optimizer_betas):
            raise ConfigurationError('optimizer_betas must contain two finite values within[0,1)')
        return self

    def fingerprint(self):
        return hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()

    def save(self, directory):
        p=Path(directory); p.mkdir(parents=True,exist_ok=True)
        (p/'resolved_config.yaml').write_text(yaml.safe_dump(asdict(self),sort_keys=False,allow_unicode=True))
        defaults=asdict(Config())
        changes={k:v for k,v in asdict(self).items() if v != defaults[k]}
        (p/'config_diff.json').write_text(json.dumps(changes,ensure_ascii=False,indent=2))


def _decode(value, typ, path):
    if is_dataclass(typ):
        if not isinstance(value,dict):
            raise ConfigurationError(f'{path} must be a mapping')
        names={f.name for f in fields(typ)}
        unknown=set(value)-names
        if unknown:
            raise ConfigurationError(f'Unknown fields at {path}: {sorted(unknown)}')
        hints=get_type_hints(typ)
        return typ(**{k:_decode(v,hints[k],f'{path}.{k}') for k,v in value.items()})
    origin=get_origin(typ)
    if origin in (Union,types.UnionType):
        for option in get_args(typ):
            try:
                return _decode(value,option,path)
            except ConfigurationError:
                pass
        raise ConfigurationError(f'{path}: expected {typ}, got {type(value).__name__}')
    if origin is list:
        if not isinstance(value,list):
            raise ConfigurationError(f'{path} must be list')
        return [_decode(v,get_args(typ)[0],path) for v in value]
    if typ is type(None) and value is None:
        return None
    if typ is float and isinstance(value,(float,int)) and not isinstance(value,bool):
        import math
        if not math.isfinite(value):
            raise ConfigurationError(f'{path} must be finite')
        return float(value)
    if type(value) is not typ:
        raise ConfigurationError(f'{path}: expected {typ}, got {type(value).__name__}')
    return value


def load_config(path):
    value=yaml.safe_load(Path(path).read_text())
    return _decode(value,Config,'config').validate()

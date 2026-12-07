"""Stage requirements are enforced before allocating training models."""
from dataclasses import dataclass,asdict
from pathlib import Path

class MissingAsset(RuntimeError):
    pass

@dataclass(frozen=True)
class Stage:
    name: str
    trainable: tuple[str,...]
    objectives: tuple[str,...]
    requirements: tuple[str,...]

STAGES={
    'codec':Stage('codec',('codec','discriminator'),('spectral','mel','kl','adversarial','feature_matching'),('data_manifest',)),
    'score_sft':Stage('score_sft',('barbet',),('answer_only_cross_entropy','retention'),('data_manifest','barbet','score_manifest','retention_manifest')),
    'renderer':Stage('renderer',('score','microtiming','bridge','flow'),('flow_matching',),('data_manifest','codec')),
    'joint_control':Stage('joint_control',('score','microtiming','bridge','flow','conditioner','duration_cost'),('flow_matching','structured_duration','retention'),('data_manifest','codec','flow','barbet','paired_controls','retention_manifest')),
    'speaker_robust':Stage('speaker_robust',('reference','flow','bridge'),('flow_matching','waveform_identity'),('data_manifest','codec','flow','reference','verifier','calibration')),
    'long_rollout':Stage('long_rollout',('flow','bridge'),('flow_matching','accepted_history'),('data_manifest','codec','flow','verifier','calibration')),
    'distill':Stage('distill',('flow',),('teacher_endpoint',),('data_manifest','codec','flow','teacher')),
}


def preflight(config,stage):
    if stage not in STAGES:
        raise ValueError(f'Unknown stage: {stage}')
    cfg=config.validate(); spec=STAGES[stage]
    expected_policy={'score_sft':'full','joint_control':'speech_adapters'}.get(stage,'frozen')
    if cfg.barbet.train_policy!=expected_policy:
        raise ValueError(f'{stage} requires barbet.train_policy={expected_policy}')
    if stage=='joint_control' and not cfg.barbet.conditioning:
        raise ValueError('joint_control requires actual Barbet conditioning')
    assets={'data_manifest':cfg.paths.data_manifest,'codec':cfg.codec.checkpoint,'flow':cfg.flow.checkpoint,
            'barbet':cfg.barbet.checkpoint_path,'score_manifest':cfg.paths.score_manifest,
            'retention_manifest':cfg.training.retention_manifest,'paired_controls':cfg.training.paired_control_manifest,
            'reference':cfg.speaker.reference_manifest,'verifier':cfg.speaker.verifier_checkpoint,
            'calibration':cfg.speaker.calibration_path,'teacher':cfg.flow.teacher_checkpoint}
    missing=[]
    for name in spec.requirements:
        value=assets[name]
        if value is None or not Path(value).exists():
            missing.append(name)
    if stage!='codec' and cfg.barbet.conditioning and cfg.barbet.cached_states is None and stage!='score_sft':
        missing.append('provenance-checked barbet.cached_states (run cache-barbet)')
    if not cfg.paths.data_roots:
        missing.append('paths.data_roots')
    if cfg.execution.mode=='full':
        if not cfg.paths.validation_manifest or not Path(cfg.paths.validation_manifest).is_file():
            missing.append('validation_manifest')
        if cfg.data.source_revision=='unconfigured' or cfg.data.split_revision=='unconfigured':
            missing.append('data source/split revisions')
        if cfg.barbet.conditioning and not cfg.barbet.resolved_commit:
            missing.append('immutable barbet.resolved_commit')
    if missing:
        raise MissingAsset('BLOCKED_EXTERNAL_ASSET: configure '+', '.join(sorted(set(missing))))
    return asdict(spec)


def apply_trainability(bundle,stage):
    if stage not in STAGES:
        raise ValueError(stage)
    names=set(STAGES[stage].trainable)
    for name,module in bundle.named_children():
        active=name in names
        module.requires_grad_(active)
        module.train(active)
    return {n:p.requires_grad for n,p in bundle.named_parameters()}

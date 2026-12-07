"""One AcousticFlow/AudioVAE system backs every size, stage and deployment."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import json
import torch
from torch import nn
from ..models.audio_vae import AudioVAE,LatentNormalizer
from ..models.score_encoder import ScoreEncoder
from ..models.microtiming import MicroTimingEncoder
from ..models.acoustic_bridge import AcousticBridge
from ..models.acoustic_flow import AcousticFlow,FlowConditions
from ..models.reference_encoder import ReferenceEncoder
from ..models.barbet_conditioner import BarbetConditioner
from .stages import MissingAsset


class SpeechSystem(nn.Module):
    def __init__(self,config,phone_vocab_size=256):
        super().__init__()
        self.config=config.validate(); self.phone_vocab_size=phone_vocab_size
        c,f,s=config.codec,config.flow,config.speaker
        self.codec=AudioVAE(width=c.width,latent_dim=c.latent_dim,strides=(5,4,4,3,4),depth=c.depth,
                            activation_checkpointing=config.distributed.activation_checkpointing,
                            encoder_frame_end=c.encoder_frame_end,decoder_upsample_mode=c.decoder_upsample_mode,
                            decoder_output_nonlinearity=c.decoder_output_nonlinearity,
                            encoder_downsample_mode=c.encoder_downsample_mode,weight_norm=c.weight_norm,
                            zero_conv_bias=c.zero_conv_bias,residual_gain_init=c.residual_gain_init)
        dim=c.latent_dim
        from ..models.discriminators import DiscriminatorBank
        self.discriminator=DiscriminatorBank(width=max(2,c.width))
        self.score=ScoreEncoder(phone_vocab=phone_vocab_size,width=f.score_width,depth=f.score_depth)
        self.microtiming=MicroTimingEncoder(f.score_width,f.score_width)
        self.bridge=AcousticBridge(hidden_size=1536,width=f.score_width)
        self.conditioner=BarbetConditioner(1536,max(4,f.width),path='frozen')
        self.flow=AcousticFlow(latent_dim=dim,width=f.width,depth=f.depth,condition_dim=f.score_width,
                               identity_dim=s.embedding_dim,history_frames=f.history_frames,
                               history_injection='late' if f.history_injection_layer>0 else 'early')
        self.reference=ReferenceEncoder(width=s.width,identity_dim=s.embedding_dim,depth=s.depth)
        self.normalizer=LatentNormalizer(dim)
        self.duration_cost=nn.Linear(f.score_width,3)
        self.barbet=None
        self.tokenizer=None
        self.verifier=None
        self.teacher=None

    def model_config(self):
        return {'config':asdict(self.config),'phone_vocab_size':self.phone_vocab_size}

    def conditions(self,batch):
        tones=batch['tones'] if self.config.control.tone_sandhi else torch.zeros_like(batch['tones'])
        scalars=batch['scalars']
        if not self.config.control.pressure:
            scalars=scalars.clone();scalars[...,4:]=0
        encoded=self.score(batch['phones'],batch['languages'],tones,batch['stress'],scalars,batch['control_mask'])
        if self.config.control.microtiming:
            hard=self.microtiming(encoded,batch['control_mask'])
        else:
            # Explicit order-insensitive ablation, not default.
            padded=torch.nn.functional.pad(encoded,(0,0,0,encoded.shape[1]%2))
            hard=padded.reshape(padded.shape[0],-1,2,padded.shape[-1]).mean(2)
        context=None
        if self.config.barbet.conditioning:
            if 'barbet_states' in batch:
                states=self.conditioner(batch['barbet_states'],batch['barbet_lengths'])
            elif self.barbet is not None and 'input_ids' in batch:
                states=self.conditioner.from_model(self.barbet,batch['input_ids'],batch.get('attention_mask'))
                unit_indices=batch['unit_token_indices']
                from ..models.barbet_conditioner import select_unit_states
                states=select_unit_states(states,unit_indices,batch['unit_lengths'],batch['attention_mask'].sum(1))
            else:
                raise MissingAsset('Barbet condition requires genuine cached states or token/unit mapping')
            factor=self.codec.hop_samples//480
            units=batch['phone_units'][:,::factor][:,:hard.shape[1]]
            context=self.bridge(states,units)
        identity=batch.get('identity')
        if 'reference_waveform' in batch:
            identity=self.reference(batch['reference_waveform'],batch.get('reference_lengths'))
        return FlowConditions(hard=hard,context=context,identity=identity,
                              history=batch.get('history'),history_mask=batch.get('history_mask'),
                              known=batch.get('known'),known_mask=batch.get('known_mask'))

    def forward(self,batch,mode='flow',noise=None,t=None):
        # Entire trainable path enters the DDP/FSDP root forward.
        if mode=='codec':
            return self.codec(batch['waveform'],batch['waveform_lengths'])
        if mode=='discriminate':
            return self.discriminator(batch['waveform'])
        if mode=='codec_losses':
            return self.codec_losses(batch)
        if mode=='discriminator_losses':
            return self.discriminator_losses(batch)
        if mode=='score_sft':
            if self.barbet is None:
                raise MissingAsset('Barbet native model required')
            output=self.barbet(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],use_cache=False,return_dict=True)
            logits=output.logits[:,:-1].float(); labels=batch['labels'][:,1:]
            loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),labels.reshape(-1),ignore_index=-100,reduction='sum')
            return {'sft':(loss,(labels!=-100).sum())}
        target,valid_mask=self.encode_target(batch)
        cond=self.conditions(batch)
        from ..training.objectives import flow_matching_loss
        result=flow_matching_loss(self.flow,target,cond,valid_mask,noise=noise,t=t,generation_mask=batch.get('generation_mask'),known_mask=batch.get('known_mask'))
        terms={'flow': (result[1]['loss_sum'], result[1]['valid_count'])}
        if mode in {'joint_control','speaker_robust','long_rollout','distill'}:
            from .advanced import advanced_objectives
            terms.update(advanced_objectives(self,batch,mode,noise=noise,t=t))
        return terms

    def codec_noise_scale(self,batch):
        c=self.config.codec;elapsed=batch.get('global_step',0)-c.deterministic_warmup_steps
        if elapsed < 0:
            return 0.0
        return min(1.0,(elapsed+1)/c.posterior_noise_ramp_steps) if c.posterior_noise_ramp_steps else 1.0

    def codec_losses(self,batch):
        from .objectives import codec_generator_losses
        totals={}; metrics={}
        for i,n in enumerate(batch['waveform_lengths'].tolist()):
            real=batch['waveform'][i:i+1,:,:n]
            fake,posterior=self.codec(real,torch.tensor([n],device=real.device),noise_scale=self.codec_noise_scale(batch))
            bandwidth=batch['bandwidth'][i:i+1]
            losses=codec_generator_losses(real,fake,posterior,torch.tensor([n],device=real.device),self.discriminator,
                bandwidth_hz=bandwidth,kl_weight=self.config.codec.kl_weight,
                kl_warmup=min(1.,(batch.get('global_step',0)+1)/max(1,self.config.codec.kl_warmup_steps)),
                free_bits=self.config.codec.free_bits,adversarial_weight=self.config.codec.adversarial_weight,
                feature_weight=self.config.codec.feature_weight,waveform_l1_weight=self.config.codec.waveform_l1_weight,
                spectral_rms_floor=self.config.codec.spectral_rms_floor,mel_weight=self.config.codec.mel_weight)
            for name,value in losses.items():
                totals[name]=totals.get(name,0)+value
            for name,value in posterior.statistics().items():
                metrics[name]=metrics.get(name,0)+value
        n=len(batch['waveform_lengths'])
        return {'codec':(totals['total'],n),'diagnostics':{k:v.detach()/n for k,v in {**totals,**metrics}.items()}}

    def discriminator_losses(self,batch):
        from .objectives import codec_discriminator_loss
        total=0
        for i,n in enumerate(batch['waveform_lengths'].tolist()):
            real=batch['waveform'][i:i+1,:,:n]
            lengths=torch.tensor([n],device=real.device)
            with torch.no_grad():
                fake,_=self.codec(real,lengths,noise_scale=self.codec_noise_scale(batch))
            total=total+codec_discriminator_loss(real,fake,lengths,self.discriminator,batch['bandwidth'][i:i+1])
        return {'discriminator':(total,len(batch['waveform_lengths']))}

    def encode_target(self,batch):
        with torch.no_grad():
            if 'cached_latent' in batch:
                target=batch['cached_latent'].detach()
                mask=batch['latent_mask']
            else:
                posterior=self.codec.encode(batch['waveform'],batch['waveform_lengths'])
                target=posterior.mean if self.config.codec.posterior_target=='mean' else posterior.sample()
                mask=posterior.valid_mask
            if self.normalizer.count.item()>0:
                target=self.normalizer(target)*mask[...,None]
            return target,mask

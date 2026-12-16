"""Offline loaders for the retained learned feature backbones. No hub downloads."""
import os, sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'best/source'))
sys.path.insert(0,str(ROOT/'best/vendor'))
os.environ['XFORMERS_DISABLED']='1'
import torch
import torch.nn.functional as F
from portable_deit_tiny_classifier import PortableDeiTTinyClassifier
from portable_convnext_tiny import ConvNeXtIdentity
from portable_siglip_vision import PortableSiglipVision,prepare_siglip_pixels


class RetainedDino(torch.nn.Module):
    def __init__(self,state):
        super().__init__()
        from dinov2.hub.backbones import dinov2_vits14_reg
        self.backbone=dinov2_vits14_reg(pretrained=False)
        self.backbone.pos_embed=torch.nn.Parameter(torch.empty_like(state['backbone.pos_embed']),requires_grad=False)
        self.classifier=torch.nn.Linear(768,1025)
        for name in ['feature_mean','feature_std','rgb_mean','rgb_std']:
            self.register_buffer(name,torch.empty_like(state[name]))
        self.load_state_dict(state)

    def features(self,x):
        p=(F.interpolate((x+1)/2,size=(112,112),mode='bilinear',align_corners=False)-self.rgb_mean)/self.rgb_std
        v=self.backbone.forward_features(p)
        features=torch.cat([v['x_norm_clstoken'],v['x_norm_patchtokens'].mean(1)],dim=1)
        return (features-self.feature_mean)/self.feature_std

    def forward(self,x):return self.classifier(self.features(x))


class RetainedSiglip(torch.nn.Module):
    def __init__(self):
        super().__init__()
        assets=ROOT/'artifacts/round833_clean_foundation_assets'
        self.encoder=PortableSiglipVision(json.loads((assets/'siglip_vision_config.json').read_text(encoding='utf-8')))
        self.classifier=torch.nn.Linear(1536,1025)
        self.processor=json.loads((assets/'siglip_preprocessor_config.json').read_text(encoding='utf-8'))

    def prepare_raw(self,raw):return torch.from_numpy(prepare_siglip_pixels(raw,self.processor))

    def features(self,x):
        pooled,tokens=self.encoder(x)
        return torch.cat([pooled,tokens.mean(1)],dim=1)

    def forward(self,x):return self.classifier(self.features(x))


def load_backbone(name,device='cpu'):
    if name=='dino':
        path=ROOT/'artifacts/round589_register_averaging_known_probe/anchored_mean3/research_model.pt'
        model=RetainedDino(torch.load(path,map_location='cpu',weights_only=False,mmap=True)['state'])
    elif name=='tiny':
        path=ROOT/'artifacts/round739_tiny_feature_assets/research_tiny_initial.pt'
        ck=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        model=PortableDeiTTinyClassifier();model.load_state_dict(ck['state'] if 'state' in ck else ck)
    elif name=='clean_cnn':
        path=ROOT/'artifacts/round835_clean_foundation_owner/round838_clean_convnext/remote_output/research_clean_cnn_24000_ema.pt'
        model=ConvNeXtIdentity();model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True,mmap=True))
    elif name=='clean_siglip':
        path=ROOT/'artifacts/round872_amp_siglip_lr_owner/remote_output/research_body3x/research_siglip_24000_ema.pt'
        model=RetainedSiglip();model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True,mmap=True))
    else:raise ValueError('Choose dino, tiny, clean_cnn, or clean_siglip')
    return model.eval().to(device)


@torch.no_grad()
def mean_flip_features(model,raw):
    """uint8[N,32,32] -> clean/hflip mean features, using retained preprocessing."""
    import numpy as np
    x=model.prepare_raw(raw) if hasattr(model,'prepare_raw') else torch.from_numpy(np.asarray(raw,dtype='float32').copy()[:,None]/127.5-1)
    device=next(model.parameters()).device;x=x.to(device)
    return ((model.features(x)+model.features(x.flip(-1)))*.5).cpu().numpy()

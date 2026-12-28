"""Five fixed-window variants of the terminal attention GTCA network."""
import torch
from torch import nn
from src.ultra_speed_decoding.gtca_net import GTCANet


class MagnitudeStem(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1,8,9,padding=4,bias=False)
        self.pool = nn.AvgPool1d(4)

    def forward(self,x):
        return self.pool(self.conv(x).abs())


class DualStem(nn.Module):
    def __init__(self):
        super().__init__()
        self.short = nn.Conv1d(1,4,5,padding=2)
        self.long = nn.Conv1d(1,4,25,padding=12)
        self.pool = nn.Sequential(nn.LeakyReLU(.3),nn.MaxPool1d(4))

    def forward(self,x):
        return self.pool(torch.cat([self.short(x),self.long(x)],1))


class Variant(GTCANet):
    def __init__(self,kind,mean=(0.,0.),scale=(1.,1.),target_scale=1.):
        super().__init__(mean,scale,target_scale)
        self.kind = kind
        if kind in ('magnitude','compact'):
            self.muscle_stems = nn.ModuleList([MagnitudeStem(),MagnitudeStem()])
        elif kind=='multiscale':
            self.muscle_stems = nn.ModuleList([DualStem(),DualStem()])
        elif kind=='pyramid':
            self.context = nn.Sequential(nn.LayerNorm(6*64),nn.Linear(6*64,64),nn.GELU())
        elif kind!='envelope':
            raise ValueError(kind)
        if kind in ('envelope','compact'):
            self.energy = nn.Linear(4,64)
        if kind=='compact':
            for block in self.blocks:
                block.channel.input = nn.Linear(64,64)
                block.channel.output = nn.Linear(32,64)

    def forward(self,x):
        local = self.token_pool(self.frontend(self.waveform_features(x)))
        z = self.embedding(local.transpose(1,2))+self.position
        if self.kind in ('envelope','compact'):
            rms = (self.normalize_waveform(x).reshape(-1,2,20,20).square().mean(-1)+1e-8).sqrt()
            a,b = rms.log1p().unbind(1)
            z = z+self.energy(torch.stack((a,b,a-b,a*b),-1))
        z = self.blocks(z)
        h = self.readout(z)
        if self.kind=='pyramid':
            bins = z.reshape(-1,4,5,64).mean(2)
            h = h+self.context(torch.cat([bins,bins.reshape(-1,2,2,64).mean(2)],1).flatten(1))
        return self.head(h)*self.target_scale

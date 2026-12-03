import numpy as np
import torch
from torch import nn
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.keys=nn.Sequential(nn.Linear(768,160),nn.Tanh(),nn.Linear(160,10))
        self.h=nn.Sequential(nn.Linear(1536,320),nn.GELU(),nn.LayerNorm(320),nn.Dropout(.15))
        self.w=nn.Parameter(torch.empty(10,320,4));self.bias=nn.Parameter(torch.zeros(10,4))
    def forward(self,h,mask):
        att=self.keys(h).masked_fill(~mask.unsqueeze(-1),-1e4).softmax(1)
        z=self.h(torch.cat([att.transpose(1,2)@h,h[:,:1].expand(-1,10,-1)],-1))
        return (z.unsqueeze(-1)*self.w).sum(2)+self.bias

def per_pair(g,p):
    truth=g[:,:,None]==np.arange(1,4)
    pred=p[:,:,None]==np.arange(1,4)
    return (2*(truth&pred).sum(0)/np.maximum(1,truth.sum(0)+pred.sum(0))).flatten()


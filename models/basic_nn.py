import torch
import torch.nn as nn
import torch.nn.functional as F
from consts import *

"""
Takes as input (a1, ..., an) cat (one hot of l) cat (one hot of r)

Returns the normalised sum
"""
class BasicNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fwd = nn.Sequential(
            nn.Linear(3 * N_TRAIN, 3 * N_TRAIN + 3),
            nn.ReLU(),
            nn.Linear(3 * N_TRAIN + 3, 128),
            nn.Linear(128, 64),
            nn.Linear(64, 1)
        )

    def forward(self, a, l, r):
        # a is (B, n) 
        l = F.one_hot(l.squeeze(dim=-1), num_classes=a.shape[1]).float() # (B, n)
        r = F.one_hot(r.squeeze(dim=-1), num_classes=a.shape[1]).float() # (B, n)
        
        return self.fwd(torch.cat([a, l, r], dim=-1))
    
    def range_query(self, a, l, r):
        return self.forward(a, l, r)
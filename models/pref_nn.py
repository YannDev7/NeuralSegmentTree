import torch
import torch.nn as nn
import torch.nn.functional as F
from consts import *

class PrefNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fwd = nn.Sequential(
            nn.Linear(3 * (N_TRAIN + 1), 3 * (N_TRAIN + 1) + 3),
            nn.ReLU(),
            nn.Linear(3 * (N_TRAIN + 1) + 3, 128),
            nn.Linear(128, 64),
            nn.Linear(64, 1)
        )

    def forward(self, a, l, r):
        B = a.shape[0]
        a = torch.cat([torch.zeros((B, 1)), torch.cumsum(a, dim=-1)], dim=-1)
        l = F.one_hot(l.squeeze(dim=-1), num_classes=a.shape[1]).float()
        r = F.one_hot(r.squeeze(dim=-1), num_classes=a.shape[1]).float()

        return self.fwd(torch.cat([a, l, r], dim=-1))
    
    def range_query(self, a, l, r):
        return self.forward(a, l, r)
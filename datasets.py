import torch
from torch.utils.data import Dataset
from consts import *

class RangeSum(Dataset):
    def __init__(self, n, n_samples):
        super().__init__()
        self.n_samples = n_samples
        self.n = n
        self.data = [self.gen() for _ in range(n_samples)]

    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        return self.data[idx]
    
    def gen(self):
        a = torch.randn((self.n,))
        l = torch.randint(0, self.n, (1,))
        r = torch.randint(l, self.n , (1,)) # (!) end INCLUDED
        s = torch.tensor([torch.sum(a[l:r+1])])
        return (a, (l,r)), s

class MaxSubarray(Dataset):
    def __init__(self, n, n_samples):
        super().__init__()
        self.n_samples = n_samples
        self.n = n
        self.data = [self.gen() for _ in range(n_samples)]

    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        return self.data[idx]
    
    def max_subarray_sum(self, a):
        bst = 0
        cum = 0
        mnPref = 0
        for v in a:
            cum += v
            bst = max(bst, cum - mnPref)
            mnPref = min(mnPref, cum)
        return bst

    def gen(self):
        a = torch.randint(-2, 2, (self.n,)).float()
        l = torch.randint(0, self.n, (1,))
        r = torch.randint(l, self.n, (1,))
        s = torch.tensor([self.max_subarray_sum(a[l:r+1])]).float()
        return (a, (l, r)), s

        
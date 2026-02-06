import torch
import torch.nn as nn
from consts import *

def op_sum(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return a + b

def identity(v):
    return v

"""
a = MonoidSum(42, 0)
b = MonoidSum(2)
print(op_sum(a, b).v)
"""

class Segtree:
    def __init__(self, proj_in, proj_out, op, a=[], n=4):
        self.proj_in = proj_in
        self.proj_out = proj_out
        self.op = op
        self.n = n
        self.po = 1
        self.a = a
        while self.po <= 2 * n:
            self.po *= 2
        self.tree = [None for _ in range(self.po)]
        if a != []:
            self.build(1, 0, self.n - 1)

    def build(self, node, cur_l, cur_r):
        if cur_l == cur_r:
            #print(f"cur {self.a[:, cur_l]}")
            self.tree[node] = self.proj_in(self.a[:, cur_l])
            #print(f"tree shape {self.tree[node].shape}")
            return

        mid = (cur_l + cur_r) // 2
        self.build(2 * node, cur_l, mid)
        self.build(2 * node + 1, mid + 1, cur_r)
        self.tree[node] = self.op(self.tree[2 * node], self.tree[2 * node + 1])

    def q(self, node, cur_l, cur_r, q_l, q_r):
        #print(cur_l, cur_r)
        if cur_r < q_l or cur_l > q_r:
            return None
        
        if q_l <= cur_l and cur_r <= q_r:
            return self.tree[node]
        
        mid = (cur_l + cur_r) // 2
        a = self.q(2 * node, cur_l, mid, q_l, q_r)
        b = self.q(2 * node + 1, mid + 1, cur_r, q_l, q_r)
        return self.op(a, b)

    def range_query(self, l, r):
        return self.proj_out(self.q(1, 0, self.n - 1, l, r))

"""
seg = Segtree(MonoidSum, op_sum, a=[1,2,3,4], n=4)
print(seg.range_query(1, 2))
print(seg.range_query(0, 2))
"""

class NeuralOpSum(nn.Module):
    def __init__(self, d_emb):
        super().__init__()
        self.fwd = nn.Sequential(
            nn.Linear(2 * d_emb, d_emb),
        )

    def forward(self, a, b):
        if a is None:
            return b
        if b is None:
            return a
        x = torch.cat([a, b], dim=-1)
        return self.fwd(x)
    
class NeuralOpSubarray(nn.Module):
    def __init__(self, d_emb):
        super().__init__()
        self.fwd = nn.Sequential(
            nn.Linear(2 * d_emb, 4 * d_emb),
            nn.LayerNorm(4 * d_emb),
            nn.GELU(),
            nn.Linear(4 * d_emb, d_emb),
            nn.GELU(),
            nn.Linear(d_emb, d_emb)
        )

    def forward(self, a, b):
        if a is None:
            return b
        if b is None:
            return a
        x = torch.cat([a, b], dim=-1)
        return a + b + self.fwd(x)

class NeuralSegtree(nn.Module):
    def __init__(self, d_emb, d_out, op=NeuralOpSum):
        super().__init__()
        self.op = op(d_emb)
        self.d_emb = d_emb
        self.proj_in = nn.Linear(1, d_emb)
        self.proj_out = nn.Linear(d_emb, d_out)
    
    def seg(self, a):
        return Segtree(self.proj_in, self.proj_out, self.op, a=a, n=a.shape[1])
    
    def forward(self, a, l, r):
        return self.seg(a).range_query(l[:,], r[:,]).unsqueeze(0)
    
    def range_query(self, a, l, r):
        return self.forward(a, l, r)

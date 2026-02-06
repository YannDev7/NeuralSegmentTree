from consts import *
from datasets import *
from models.segtree import *
import torch.nn.functional as F

def eval_model(model, n=N_TRAIN, n_samples=42, D=RangeSum):
    model.eval()
    dataset = D(n, n_samples)
    tot_loss = 0
    for (a, (l, r)), s in dataset:
        ans = model.range_query(a.unsqueeze(0), l.unsqueeze(0), r.unsqueeze(0))
        tot_loss += torch.sum((ans - s)**2)

    return (tot_loss / n_samples).item()

def eval_segtree_range_sum(n=N_TRAIN, n_samples=42):
    dataset = RangeSum(n, n_samples)
    tot_loss = 0
    for (a, (l, r)), s in dataset:
        model = Segtree(identity, identity, op_sum, a=a.unsqueeze(0), n=n)
        ans = model.range_query(l, r)
        tot_loss += (ans - s)**2

    return (tot_loss / n_samples).item()
        
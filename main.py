import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from datasets import *
from consts import *
from models.basic_nn import *
from models.pref_nn import *
from eval import *
import matplotlib

import matplotlib.pyplot as plt

matplotlib.rcParams.update({'font.size': 22})

def train(model, loader, MX_IT=3000, mod=50, D=RangeSum, lr=3e-4, prayge=False):
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4)
    train_loss = []
    test_loss = []

    for epoch in range(MX_IT):
        model.train()
        tot_loss = 0
        it = 0

        for (a, (l, r)), s in loader:
            ans = model(a, l, r)
            
            loss = None
            if prayge:
                def associativity_loss(op, d_emb):
                    a, b, c = torch.randn(3, 1, d_emb), torch.randn(3, 1, d_emb), torch.randn(3, 1, d_emb)
                    left = op(a, op(b, c))
                    right = op(op(a, b), c)
                    return F.mse_loss(left, right)
                
                loss = F.mse_loss(ans.float(), s.float()) + 0.2 * associativity_loss(model.op, model.d_emb)
            else:
                loss = F.mse_loss(ans.float(), s.float())
            
            optim.zero_grad()
            loss.backward()
            optim.step()

            tot_loss += loss.item()
            it += 1

        train_loss.append(tot_loss / it)

        model.eval()
        test_loss.append(eval_model(model, D=D, n_samples=129))

        if epoch % mod == 0:
            print(f"Epoch {epoch} | MSE_train = {tot_loss / it} | MSE_test = {test_loss[-1]}")

    plt.plot(test_loss, label="Testing Loss")
    plt.plot(train_loss, label="Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training Loss Over Time")
    plt.legend()
    plt.grid(True)
    plt.show()

    return model

def dumb():
    dataset = RangeSum(N_TRAIN, 100)
    loader = DataLoader(dataset, batch_size=128)
    #model = BasicNN()
    model = PrefNN()
    model = train(model, loader)

    print(f"Eval pref = {eval_model(model, D=RangeSum)}")

#dumb()

print(f"Eval segtree = {eval_segtree_range_sum()}")

def neural_segtree_rangesum():
    dataset = RangeSum(N_TRAIN, 100)
    loader = DataLoader(dataset, batch_size=1)
    model = NeuralSegtree(1, 1)
    model = train(model, loader, MX_IT=500, mod=25)
    print(f"Eval neural_segtree rangesum = {eval_model(model, D=RangeSum)}")

#neural_segtree_rangesum()

def neural_segtree_mxsubarray():
    dataset = MaxSubarray(N_TRAIN, 1000)
    loader = DataLoader(dataset, batch_size=1)
    model = NeuralSegtree(8, 1, op=NeuralOpSubarray)
    model = train(model, loader, MX_IT=180, mod=25, D=MaxSubarray, lr=3e-4, prayge=True)
    print(f"Eval neural_segtree max subarray = {eval_model(model, D=MaxSubarray)}")

neural_segtree_mxsubarray()

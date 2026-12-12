"""10-second GPU check of the two CUDA-graph facts the whole-step graph depends on.

1. Dropout/bernoulli inside a captured graph: does torch.cuda.manual_seed(s) before a replay give the same masks as eager
   execution after the same seed, and do consecutive replays advance the stream like consecutive eager calls?
2. Replay of a tiny forward+backward+fused-AdamW(capturable, tensor lr) step: bitwise equal to eager from the same state?
"""
import json

import torch

torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
out = {}

# ---- 1. RNG
x = torch.ones(4096, device=dev)
static_out = torch.empty_like(x)
side = torch.cuda.Stream()
side.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(side):
    for _ in range(3):
        torch.nn.functional.dropout(x, 0.1, True)
torch.cuda.current_stream().wait_stream(side)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    static_out.copy_(torch.nn.functional.dropout(x, 0.1, True))


def eager(seed, n):
    torch.cuda.manual_seed(seed)
    return [torch.nn.functional.dropout(x, 0.1, True).clone() for _ in range(n)]


def replayed(seed, n):
    torch.cuda.manual_seed(seed)
    res = []
    for _ in range(n):
        graph.replay()
        res.append(static_out.clone())
    return res


for seed in (7, 8):
    e, r = eager(seed, 3), replayed(seed, 3)
    out[f"rng_seed{seed}_replay_equals_eager"] = [bool(torch.equal(a, b)) for a, b in zip(e, r)]
a, b = replayed(7, 1)[0], replayed(8, 1)[0]
out["rng_reseed_changes_masks"] = not torch.equal(a, b)

# ---- 2. tiny training step
def make():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(64, 1)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(1e-3, device=dev), weight_decay=0.05, fused=True, capturable=True)
    return model, opt


data = torch.randn(256, 16, device=dev)
target = torch.randn(256, 1, device=dev)


def body(model, opt):
    opt.zero_grad(set_to_none=True)
    loss = (model(data) - target).abs().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0)
    opt.step()
    return loss


m1, o1 = make()
torch.cuda.manual_seed(5)
eager_losses = [body(m1, o1).detach().clone() for _ in range(4)]

m2, o2 = make()
snapshot = [p.detach().clone() for p in m2.parameters()]
state0 = None
side = torch.cuda.Stream()
side.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(side):
    for _ in range(3):
        body(m2, o2)
torch.cuda.current_stream().wait_stream(side)
g2 = torch.cuda.CUDAGraph()
o2.zero_grad(set_to_none=True)
with torch.cuda.graph(g2):
    static_loss = body(m2, o2)
with torch.no_grad():  # restore the initial weights and optimizer state (warm-up and capture moved them)
    for p, s in zip(m2.parameters(), snapshot):
        p.copy_(s)
    for p in m2.parameters():
        for v in o2.state[p].values():
            if torch.is_tensor(v):
                v.zero_()
torch.cuda.manual_seed(5)
graph_losses = []
for _ in range(4):
    g2.replay()
    graph_losses.append(static_loss.clone())
out["step_losses_equal"] = [bool(torch.equal(a, b)) for a, b in zip(eager_losses, graph_losses)]
out["step_params_equal"] = all(torch.equal(a, b) for a, b in zip(m1.parameters(), m2.parameters()))
out["step_max_param_diff"] = max(float((a - b).abs().max()) for a, b in zip(m1.parameters(), m2.parameters()))
print(json.dumps(out, indent=1))

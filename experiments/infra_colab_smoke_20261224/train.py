"""Template entry for a Colab job: checkpoint, PAUSED.json + exit 2 to go on in a new runtime, completion.json + exit 0 at the end."""
import argparse
import json
from pathlib import Path

import torch

STEPS, PAUSE_AT = 40, 20


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    x = torch.randn(4096, 16, device="cuda")  # synthetic: no dataset row leaves the desktop
    y = x.sum(1, keepdim=True)
    net = torch.nn.Linear(16, 1).cuda()
    opt = torch.optim.AdamW(net.parameters(), 0.05)
    ckpt, step = out / "checkpoint.pt", 0
    if ckpt.is_file():
        state = torch.load(ckpt, map_location="cuda", weights_only=True)
        net.load_state_dict(state["net"]), opt.load_state_dict(state["opt"])
        step = state["step"]
    resumed_from = step
    while step < STEPS:
        loss = (net(x) - y).square().mean()
        opt.zero_grad(), loss.backward(), opt.step()
        step += 1
        print(json.dumps({"step": step, "loss": loss.item()}), flush=True)
        if step == PAUSE_AT:
            break
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step}, ckpt)
    (out / "result.json").write_text(json.dumps({"step": step, "resumed_from": resumed_from, "loss": loss.item(), "gpu": torch.cuda.get_device_name()}))
    Path("PAUSED.json" if step < STEPS else "completion.json").write_text(json.dumps({"step": step}))  # at remote_root
    return 2 if step < STEPS else 0


if __name__ == "__main__":
    raise SystemExit(main())

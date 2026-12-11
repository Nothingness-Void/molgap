"""Run c1_fine.py for several seeds one after another inside one arm: c1_fine_chain.py --seeds 42 43 --out DIR --wall-seconds S <c1_fine args>."""
import subprocess
import sys
import time
from pathlib import Path

args = sys.argv[1:]
seeds = []
i = args.index("--seeds") + 1
while i < len(args) and not args[i].startswith("--"):
    seeds.append(args[i]); i += 1
del args[args.index("--seeds"):i]
out = Path(args[args.index("--out") + 1]); wall = float(args[args.index("--wall-seconds") + 1])
start = time.time()
code = 0
for seed in seeds:
    cmd = list(args)
    cmd[cmd.index("--out") + 1] = str(out / f"s{seed}")
    cmd[cmd.index("--wall-seconds") + 1] = str(max(60.0, wall - (time.time() - start)))
    done = subprocess.call([sys.executable, str(Path(__file__).with_name("c1_fine.py")), "--seed", seed, *cmd])
    code = code or done
    if done:
        break
sys.exit(code)

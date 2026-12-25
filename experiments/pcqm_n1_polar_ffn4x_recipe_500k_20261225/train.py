"""N1: Polar-H + 4x FFN width expansion + linear/lambda-decay back-stage recipe."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "experiments" / "pcqm_speed_v2_20261224"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from width_expand_v5 import expand_ffn_width  # noqa: E402

from molgap.front_back.run import main  # noqa: E402
from molgap.front_back.tasks import BackTask  # noqa: E402

N1_RECIPE = dict(
    lr=3.0e-4,
    min_lr=1e-8,
    weight_decay=1e-3,
    lr_schedule="linear",
    warmup=2,
    lambda_denoise=0.3,
    lambda_end=0.02,
    ema=0.999,
)


class N1BackTask(BackTask):
    """BackTask with function-preserving 4x FFN expansion applied to pretrained M2."""

    def __init__(self, cfg, dev, norm, device="cuda", *, front, pretrained, truth, data):
        super().__init__(cfg, dev, norm, device, front=front, pretrained=pretrained, truth=truth, data=data)
        expanded = expand_ffn_width(self.model, ffn_mult=4.0, use_swiglu=False, seed=cfg["seed"])
        # Swap FFN modules in-place so TGTNet's forward hooks remain bound to self.model in eager mode too.
        for dst, src in zip(self.model.backbone.blocks, expanded.backbone.blocks):
            dst.core.ffn = src.core.ffn
        n_params = sum(p.numel() for p in self.model.parameters())
        assert 10_600_000 <= n_params <= 10_630_000, f"Unexpected N1 param count: {n_params}"


if __name__ == "__main__":
    raise SystemExit(main(stage="back", task=N1BackTask, overrides=N1_RECIPE))

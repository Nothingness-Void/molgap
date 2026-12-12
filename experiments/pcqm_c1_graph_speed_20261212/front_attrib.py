"""Front (arms base/fine) padding-vs-capture attribution on a GPU, without editing probe_front.py. Three arms, all through probe_front:

  eager_unpadded   probe_front --fast 1 --graph 0     the engine's own step (no padding, not capturable)
  eager_padded     padded body, run eagerly with the SAME padded data, static pack and capturable fused AdamW (tensor lr) as the graph
  graph_padded     padded.FrontGraphStep (probe_front --graph 1)

unpadded vs eager_padded = effect of padding; eager_padded vs graph_padded = effect of capture only. Use --deterministic.
  python front_attrib.py --front-mode eager_padded --rows 25600 --passes 3 --deterministic --out DIR
"""
import runpy
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEEDUP = HERE.parent / "pcqm_stage1_speedup_20261212"
sys.path[:0] = [str(HERE), str(SPEEDUP)]
import fast_cache  # noqa: E402

MODES = ("eager_unpadded", "eager_padded", "graph_padded")


def eager_class():
    import padded  # only after fast_cache.install: importing earlier would bind arms to the uncached pair_index

    class FrontEagerPadded(padded.FrontGraphStep):
        """FrontGraphStep without capture: first use builds the static pack, every step runs the padded body eagerly."""

        def _capture(self, key, batch):
            pack = padded.fill({}, self._arrays(batch, key))
            sb = padded.static_batch(batch, pack)
            entry = self.graphs[key] = dict(pack=pack, out=None)
            entry["graph"] = types.SimpleNamespace(replay=lambda: entry.update(out=self._body(sb)))
            self.stats["captures"] += 1
            return entry

    return FrontEagerPadded


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--front-mode" not in argv:
        raise SystemExit(f"--front-mode {MODES} is required")
    at = argv.index("--front-mode")
    mode = argv[at + 1]
    del argv[at:at + 2]
    if mode not in MODES:
        raise SystemExit(f"--front-mode must be one of {MODES}")
    install = fast_cache.install

    def patched_install(*args, **kwargs):
        result = install(*args, **kwargs)
        if mode == "eager_padded":
            import padded
            cls = eager_class()

            def attach(engine, batches):
                step = cls(engine, batches)
                engine.step = step.step
                return step

            padded.attach = attach
        return result

    fast_cache.install = patched_install
    probe = SPEEDUP / "probe_front.py"
    sys.argv = [str(probe), "--fast", "1", "--graph", "0" if mode == "eager_unpadded" else "1", *argv]
    runpy.run_path(str(probe), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

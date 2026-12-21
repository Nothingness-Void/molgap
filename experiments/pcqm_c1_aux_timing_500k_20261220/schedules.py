"""The pair runner names each single-stage output directory after its lane."""

PAIRS = {"off": ("always", "never"), "timing": ("late", "early")}


def weights(lane):
    first, last = {"always": (0.5, 0.5), "never": (0.0, 0.0),
                   "late": (0.0, 0.5), "early": (0.5, 0.0)}[lane]
    return [first] * 10 + [last] * 10

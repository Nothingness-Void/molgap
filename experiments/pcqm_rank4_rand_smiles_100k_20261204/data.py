"""Prepare only the declared OGB rows and serve deterministic token batches."""
import argparse
from array import array
from collections import Counter
import csv
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from io import TextIOWrapper
from itertools import islice
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizer import PAD, lex


TRAIN = (0, 100_000)
DEV = (500_000, 550_000)
ARCHIVE_SHA = "628ae612a3de752160929d93d1584a75257ae156e7b13d91b133d8db62e6d701"
CSV_MEMBER = "pcqm4m-v2/raw/data.csv.gz"
POOL_SIZE = 4
POOL_DRAWS = 24
ASSET_FILES = ("dataset.json", "rows.npy", "targets.npy", "offsets.npy", "tokens.npy")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_rows(archive):
    if sha256(archive) != ARCHIVE_SHA:
        raise ValueError("OGB source archive SHA-256 differs from the fixed dataset")
    with ZipFile(archive) as bundle, bundle.open(CSV_MEMBER) as raw:
        with TextIOWrapper(gzip.GzipFile(fileobj=raw), encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            for idx, row in enumerate(islice(reader, DEV[1])):
                if idx < TRAIN[1] or idx >= DEV[0]:
                    yield idx, row["smiles"], np.float32(row["homolumogap"])


def prepare_row(item):
    from rdkit import Chem

    idx, raw, target, seed = item
    lex(raw)
    mol = Chem.MolFromSmiles(raw)
    relaxed_valence = mol is None
    if relaxed_valence:
        # The pinned corpus includes hypervalent silicon. Preserve its bonds and stereo
        # and run every available sanitization operation except the strict valence check.
        sanitize = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
        mol = Chem.MolFromSmiles(raw, sanitize=False)
        if mol is not None:
            Chem.SanitizeMol(mol, sanitizeOps=sanitize)
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    if mol is None:
        raise ValueError(f"RDKit could not parse source row {idx}")
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    strings = [canonical]
    rejected = 0
    if idx < TRAIN[1]:
        rd_seed = int(np.random.SeedSequence([seed, idx]).generate_state(1)[0]) % (2**31 - 1) + 1
        for replay in (False, True):
            # Independent fresh molecule copies prevent a traversal property from affecting replay.
            sampled = Chem.MolToRandomSmilesVect(Chem.Mol(mol), POOL_DRAWS, rd_seed, True)
            if not replay:
                original = sampled
            elif sampled != original:
                raise ValueError(f"View pool changed on deterministic replay for source row {idx}")
        for view in dict.fromkeys(original):
            if view == canonical:
                continue
            trial = Chem.MolFromSmiles(view, sanitize=not relaxed_valence)
            if relaxed_valence and trial is not None:
                Chem.SanitizeMol(trial, sanitizeOps=sanitize)
                Chem.AssignStereochemistry(trial, cleanIt=True, force=True)
            if trial is None or Chem.MolToSmiles(trial, isomericSmiles=True) != canonical:
                # Some ring traversal rewrites change RDKit's interpreted E/Z stereo.
                rejected += 1
                continue
            strings.append(view)
            if len(strings) == POOL_SIZE + 1:
                break
    return idx, target, [lex(view) for view in strings], rejected, relaxed_valence


def selected_views(offsets, rows, seed, pass_index, randomize):
    if not randomize:
        return offsets[rows]
    if len(rows) % 5:
        raise ValueError("An augmented pass needs a train row count divisible by five")
    rng = np.random.default_rng(np.random.SeedSequence([seed, pass_index, 0]))
    # The full source-indexed map is stable for both arms and across batch orders.
    canonical = np.zeros(TRAIN[1], dtype=bool)
    if len(rows) != TRAIN[1]:
        canonical[rows[rng.permutation(len(rows))[:len(rows) // 5]]] = True
    else:
        canonical[rng.permutation(TRAIN[1])[:TRAIN[1] // 5]] = True
    alternatives = offsets[rows + 1] - offsets[rows] - 1
    view_rng = np.random.default_rng(np.random.SeedSequence([seed, pass_index, 1]))
    draws = view_rng.random(TRAIN[1])[rows]
    views = 1 + (draws * alternatives).astype(np.int64)
    return offsets[rows] + np.where(canonical[rows] | (alternatives == 0), 0, views)


def prepare(archive, destination, workers, seed):
    from rdkit import rdBase

    destination.mkdir(parents=True, exist_ok=True)
    paths = (destination / name for name in ASSET_FILES)
    if any(path.exists() for path in paths):
        raise FileExistsError(f"Prepare token data into a fresh directory: {destination}")
    vocabulary = {"<pad>": PAD}
    packed, ends, row_offsets = array("H"), array("I", [0]), array("I", [0])
    rows, targets, diversity = [], [], Counter()
    rejected_views = 0
    relaxed_rows = []
    maxlen = {"train_canonical": 0, "development_canonical": 0, "train_randomized": 0}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items = ((idx, raw, target, seed) for idx, raw, target in source_rows(archive))
        for idx, target, views, rejected, relaxed_valence in pool.map(prepare_row, items, chunksize=128):
            rows.append(idx)
            targets.append(target)
            if relaxed_valence:
                relaxed_rows.append(idx)
            if idx < TRAIN[1]:
                diversity[len(views) - 1] += 1
                rejected_views += rejected
            for index, tokens in enumerate(views):
                role = ("train_randomized" if index else
                        "train_canonical" if idx < TRAIN[1] else "development_canonical")
                maxlen[role] = max(maxlen[role], len(tokens))
                packed.extend(vocabulary.setdefault(token, len(vocabulary)) for token in tokens)
                ends.append(len(packed))
            row_offsets.append(len(ends) - 1)
    expected_rows = np.r_[np.arange(*TRAIN), np.arange(*DEV)]
    if not np.array_equal(rows, expected_rows) or not np.isfinite(targets).all():
        raise ValueError("Fixed row or target contract failed")
    offsets = np.asarray(row_offsets, dtype=np.int64)
    train = np.arange(TRAIN[1])
    view_digest = hashlib.sha256()
    effective_counts = []
    for pass_index in range(1, 61):
        chosen = selected_views(offsets, train, seed, pass_index, True)
        if not np.array_equal(chosen, selected_views(offsets, train, seed, pass_index, True)):
            raise ValueError("Per-pass view replay diverged")
        if np.any(chosen < offsets[train]) or np.any(chosen >= offsets[train + 1]):
            raise ValueError("A training view crossed its source row boundary")
        effective_counts.append(int(np.count_nonzero(chosen != offsets[train])))
        view_digest.update(chosen.astype("<i8").tobytes())
    if not np.all(np.diff(offsets[TRAIN[1]:]) == 1):
        raise ValueError("Development rows must carry exactly one canonical view")
    dtype = np.uint8 if len(vocabulary) <= 256 else np.uint16
    ids = np.asarray(packed, dtype=dtype)
    if np.any(ids == PAD) or len(ids) != ends[-1]:
        raise ValueError("Unexpected padding or truncation in the packed stream")
    mean = float(np.mean(targets[:TRAIN[1]], dtype=np.float64))
    std = float(np.std(targets[:TRAIN[1]], dtype=np.float64))
    metadata = dict(schema="molgap-rank4-smiles-assets-v1", source_archive_sha256=ARCHIVE_SHA,
                    source_member=CSV_MEMBER, train_bounds=TRAIN, dev_bounds=DEV, seed=seed,
                    rdkit_version=rdBase.rdkitVersion, train_rows=TRAIN[1], dev_rows=DEV[1] - DEV[0],
                    unk_tokens=0, truncations=0, raw_roundtrip_rows=len(rows),
                    canonical_roundtrip_rows=len(rows), randomized_roundtrip_views=sum(k * v for k, v in diversity.items()),
                    randomized_pool_histogram=dict(sorted(diversity.items())), pool_draws=POOL_DRAWS,
                    rejected_stereochemical_or_parse_mismatches=rejected_views,
                    relaxed_valence_source_rows=relaxed_rows,
                    assignment_replay_passes=60, assignment_sha256=view_digest.hexdigest(),
                    effective_randomized_rows_range=[min(effective_counts), max(effective_counts)],
                    vocab=list(vocabulary), max_lengths=maxlen, mean_eV=mean, std_eV=std)
    np.save(destination / "rows.npy", expected_rows, allow_pickle=False)
    np.save(destination / "targets.npy", np.asarray(targets, dtype=np.float32), allow_pickle=False)
    np.save(destination / "offsets.npy", np.concatenate((offsets, np.asarray(ends, dtype=np.int64))), allow_pickle=False)
    np.save(destination / "tokens.npy", ids, allow_pickle=False)
    (destination / "dataset.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in metadata.items() if k != "vocab"}), flush=True)


class SequenceData:
    def __init__(self, root):
        self.meta = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
        self.rows = np.load(root / "rows.npy", mmap_mode="r", allow_pickle=False)
        self.targets = np.load(root / "targets.npy", mmap_mode="r", allow_pickle=False)
        offsets = np.load(root / "offsets.npy", mmap_mode="r", allow_pickle=False)
        self.row_views = offsets[:len(self.rows) + 1]
        self.view_tokens = offsets[len(self.rows) + 1:]
        self.tokens = np.load(root / "tokens.npy", mmap_mode="r", allow_pickle=False)
        if (self.meta["source_archive_sha256"] != ARCHIVE_SHA
                or not np.array_equal(self.rows, np.r_[np.arange(*TRAIN), np.arange(*DEV)])
                or not np.all(np.diff(self.row_views[TRAIN[1]:]) == 1)):
            raise ValueError("Token asset violates the fixed role contract")

    def batches(self, rows, *, seed, pass_index, randomize, batch_size, shuffle):
        views = selected_views(self.row_views, rows, seed, pass_index, randomize)
        starts = self.view_tokens[views]
        lengths = self.view_tokens[views + 1] - starts
        widths = (lengths + 7) // 8 * 8
        rng = np.random.default_rng(np.random.SeedSequence([seed, pass_index, 2]))
        order = rng.permutation(len(rows)) if shuffle else np.arange(len(rows))
        order = order[np.argsort(widths[order], kind="stable")]
        cuts = np.flatnonzero(np.diff(widths[order])) + 1
        groups = np.split(order, cuts)
        batches = [group[i:i + batch_size] for group in groups for i in range(0, len(group), batch_size)]
        if shuffle:
            rng.shuffle(batches)
        packed = []
        for members in batches:
            positions = np.arange(widths[members[0]])
            mask = positions < lengths[members, None]
            # Masked offsets reference an existing token before replacing it with pad.
            slots = starts[members, None] + np.where(mask, positions, 0)
            packed.append((rows[members], np.where(mask, self.tokens[slots], PAD)))
        return packed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.archive, args.destination, args.workers, args.seed)

"""Stream the first N molecules (training rows 0..N-1, official order) out of the official PCQM4Mv2 train SDF archive."""
import gzip, sys, tarfile
SRC = "D:/molgap-artifacts/dft_geometry_source_20261121/pcqm4m-v2-train.sdf.tar.gz"

def molblocks(start=0, stop=None):
    with tarfile.open(SRC, "r|gz") as tf:
        for m in tf:
            f = tf.extractfile(m)
            if f is None: continue
            buf, i = [], 0
            for line in f:
                buf.append(line)
                if line.startswith(b"$$$$"):
                    if i >= start: yield i, b"".join(buf).decode()
                    i += 1; buf = []
                    if stop is not None and i >= stop: return

if __name__ == "__main__":
    n = int(sys.argv[1]); out = sys.argv[2]
    for i, blk in molblocks(0, n):
        open(f"{out}/{i}.sdf", "w", newline="\n").write(blk)

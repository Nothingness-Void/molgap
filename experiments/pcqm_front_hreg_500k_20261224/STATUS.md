# pcqm_front_hreg_500k_20261224

Question: does the polar-H chain still beat a chain whose front has the H auxiliary targets (500K)? Rule: `protocol.md`.
State: closed, **GO** (`decision.md`, `result.json`).

Correction to `decision.md`, Validity bullet: the M2-weight equality and "only the front differs" hold against the stored
heavy lane only. The stored polar lane, the primary comparator, is the full polar-H chain; `score.py` checked its
normalization, data, source and C1 settings, not an M2 hash against hreg. GO and all numbers are unchanged.

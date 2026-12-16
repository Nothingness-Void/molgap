"""Calibrate the pair convention against TGT's published RDKit baseline (MAE 0.248, RMSE 0.541 A): one ETKDG +
MMFF conformer per dev molecule, heavy-atom pairs with DFT distance < 8 A. Evaluation baseline only."""
import json

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from obabel_repro import HERE, dev_positions, smiles_table

RDLogger.DisableLog("rdApp.*")


def main():
    dev = dev_positions()
    smiles = smiles_table()[500_000:]
    rows = np.sort(np.random.default_rng(0).choice(np.flatnonzero(dev.valid), 3000, replace=False))
    total = np.zeros(6)  # n, abs, sq, <=0.2, <=0.1, <=0.05
    failed = 0
    for r in rows.tolist():
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles[r]))
        if AllChem.EmbedMolecule(mol, randomSeed=42, maxAttempts=20) < 0:
            failed += 1
            continue
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol)
        pos = mol.GetConformer().GetPositions()
        dft = dev.pos[dev.xptr[r]:dev.xptr[r + 1]].astype(np.float64)
        pos = pos[:len(dft)]
        i, j = np.triu_indices(len(dft), 1)
        truth = np.linalg.norm(dft[i] - dft[j], axis=1)
        keep = truth < 8.0
        e = np.abs(np.linalg.norm(pos[i] - pos[j], axis=1) - truth)[keep]
        total += [len(e), e.sum(), (e ** 2).sum(), (e <= 0.2).sum(), (e <= 0.1).sum(), (e <= 0.05).sum()]
    out = dict(molecules=len(rows) - failed, failed=failed, mae=total[1] / total[0],
               rmse=float(np.sqrt(total[2] / total[0])), within02=total[3] / total[0], within01=total[4] / total[0],
               within005=total[5] / total[0])
    (HERE / "results" / "rdkit_calibration.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

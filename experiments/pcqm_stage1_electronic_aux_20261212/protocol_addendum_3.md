# Addendum 3 (written 2026-12-12 afternoon, before the run): front-half residual information with a larger fitting set

Addendum 2 (D0): stacking 129 frozen-M1 numbers on frozen C1 with a 25K-row GBM gave -0.83 meV [-1.06,-0.58] versus
the [yhat]-only control: below the 1.5 meV gate, but not zero. The reader (25K-row GBM) is the weak part.

Test D1 (zero training; one inference pass on the GPU, inference only, 25% memory cap):
- Fitting set: non-tail training rows [550000, 750000) (200K rows), seen by neither frozen M1 nor frozen C1
  (both trained on [0, 500000)), so their outputs are out-of-sample like dev. Labels used only to fit the stacker.
- Evaluation: dev [500000, 550000), disjoint from the fitting rows. No cross-fit needed.
- Inputs: yhat; yhat + 129 pooled M1 pair-stream numbers; yhat + embedding + 8 molecule summaries of the 64-bin
  distribution (entropy mean/max, bimodal-pair share/max, top-1 mass, mean bin, entropy^2, atom count).
- Reader: gradient-boosted trees (L1 loss), same settings for all inputs. Control = [yhat] only.
GATE: [yhat + embedding + summaries] vs control improves dev MAE by >= 1.5 meV, paired molecule bootstrap 95% CI
entirely below 0 -> the interface carries real, readable information; next a trained test (back half reading the
richer front-half output, front half cross-fitted) may be designed in a new addendum. Otherwise close the idea.
Scope note: using labels of rows 550K..750K makes this a probe of information, not a 500K-scale candidate; any
candidate would be retrained inside the 500K roles.

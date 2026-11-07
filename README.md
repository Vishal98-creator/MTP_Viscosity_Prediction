<<<<<<< HEAD
# MTP — Temperature-Dependent Viscosity Prediction of Pure Organic Liquids

**Student:** Bisal Samanta  
**Programme:** M.Tech Chemical Engineering, IIT Guwahati  
**MTP Phase:** Phase 1  
**Primary target:** `log10(viscosity)`

## Project objective
Build a reproducible descriptor-based QSPR/ML workflow for predicting
temperature-dependent dynamic viscosity of pure organic liquids.

## Current curated data
- Experimental viscosity master: literature-derived temperature–viscosity observations
- Compound master: CAS, canonical SMILES, chemical class, Tc, Pc, NBP/Tb, ΔHvap and provenance
- Chemical classes: Strong H-bonding, Weak H-bonding, Non-polar

## Main workflow
1. Data integration and quality control
2. Exploratory data analysis
3. RDKit descriptor generation
4. Feature engineering
5. Compound-wise data splitting and preprocessing
6. Baseline ML models
7. Hyperparameter tuning
8. Chemical-class experiments
9. Classical-correlation benchmarks
10. Final model evaluation
11. Interpretability and applicability domain
12. Final result export

## Important research rules
- Keep raw data unchanged.
- Keep each valid temperature–viscosity measurement as a separate row.
- Use `Compound_ID` as the grouping key.
- Split train/test by compound, not by measurement row.
- Do not use the final test compounds during model selection.
- Retain property provenance and estimated/experimental status.
- MTP-1 is descriptor-based QSPR; ANN/GNN are reserved for later work.
=======
# MTP_Viscosity_Prediction
>>>>>>> 93261ad1fd1ca199dd9e7b20b5b803aa20eefe8f

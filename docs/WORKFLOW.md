# Coding workflow map

```text
Literature-curated raw data
        |
        v
01_Data_Integration_and_QC.ipynb
        |
        +--> identity mapping
        +--> property merge
        +--> QC / exclusions / review
        +--> log10(viscosity)
        |
        v
02_EDA.ipynb
        |
        v
03_Molecular_Descriptors.ipynb
        |
        v
04_Feature_Engineering.ipynb
        |
        v
05_Data_Splitting_and_Preprocessing.ipynb
        |
        +--> development compounds
        +--> untouched final-test compounds
        |
        v
06_Baseline_Models.ipynb
        |
        v
07_Hyperparameter_Tuning.ipynb
        |
        v
08_Chemical_Class_Experiments.ipynb
        |
        v
09_Classical_Correlation_Benchmarks.ipynb
        |
        v
10_Final_Model_Evaluation.ipynb
        |
        v
11_Interpretability_and_Applicability_Domain.ipynb
        |
        v
12_Final_Results_and_Export.ipynb
```

## MTP-1 boundary
Descriptor-based QSPR only.

ANN, GNN and more advanced physics-informed neural architectures are intentionally reserved for later work/MTP-2.

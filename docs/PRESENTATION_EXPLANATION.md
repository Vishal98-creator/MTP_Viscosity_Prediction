# Presentation / Viva explanation of the coding workflow

A concise defensible explanation:

> I first curated experimental temperature-dependent viscosity data and a separate
> compound-level identity/property table. The original source files were kept unchanged.
> Python was then used to create a reproducible data-integration pipeline. Unique compounds
> were assigned permanent Compound_ID values, measurement rows were mapped using CAS as the
> primary identifier with SMILES and standardized exact names as fallbacks, and compound-level
> thermophysical properties were joined to each experimental measurement. Automated QC checks
> were then used to identify missing or invalid values, exact duplicates and physically
> suspicious records. Suspicious points were flagged for review rather than blindly removed.
> Finally, the raw viscosity was retained while log10(viscosity) was generated as the primary
> modeling target. Molecular descriptors, feature engineering, compound-wise data splitting,
> grouped cross-validation and ML modeling were then carried out in separate reproducible notebooks.

Key point:
Each valid temperature-viscosity observation remains a separate row because temperature dependence
is part of the prediction problem.

RAW DATA FOLDER

Files currently supplied:
1. viscosity_master_raw.xlsx
   - Original source: v43_organic_liquid_viscosity_master_WITH_REID_1977 (2).xlsx
   - Main measurement sheet: Master_Dataset

2. compound_master_raw.xlsx
   - Original source: V45_GROUP_CLASSIFICATION_BATCH13_ROWS1201_1282_FINAL (2).xlsx
   - Main compound-level sheet: Merged_Compounds_Final

RULE:
Never overwrite these raw files from Python.
Every processing step must write a new file into data/interim, data/processed,
data/features or data/modeling.

These files are excluded from Git by .gitignore.

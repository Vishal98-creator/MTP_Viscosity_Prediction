# START HERE — Exact first-time setup

## A. Recommended primary workflow
Use:
- **VS Code** as the project workspace
- **Jupyter extension** to open `.ipynb` notebooks
- **GitHub private repository** for version control
- **Google Colab** only when you want a cloud runtime

This is intentionally similar to a React project workflow:
open folder -> edit/run -> git add -> commit -> push.

---

## B. First time on your Windows laptop

### 1. Extract this ZIP
Keep the extracted folder somewhere permanent, for example:

`D:\MTP\MTP-Viscosity-Prediction`

Do not work directly inside the ZIP.

### 2. Open the whole folder in VS Code
VS Code -> File -> Open Folder -> select `MTP-Viscosity-Prediction`.

### 3. Create a Python virtual environment
Open the VS Code terminal in the project root and run:

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If using Command Prompt:

```cmd
.venv\Scripts\activate
```

### 4. Install packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. VS Code extensions
Install:
- Python
- Jupyter

### 6. Select the notebook kernel
Open `notebooks/01_Data_Integration_and_QC.ipynb`.
In the top-right kernel selector choose the Python interpreter inside `.venv`.

### 7. Run only Notebook 01 first
Run cells from top to bottom.
Do NOT start Notebook 02 until Notebook 01 outputs have been checked.

---

## C. GitHub setup

Create a **Private** GitHub repository named:

`MTP-Viscosity-Prediction`

Create it empty (do not add another README if possible).

Then in the VS Code terminal:

```bash
git init
git add .
git commit -m "Initial MTP project structure"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

The raw Excel files are intentionally ignored by Git through `.gitignore`.
Your local project still contains them.

Normal daily workflow:

```bash
git pull
# work in VS Code / notebooks
git status
git add .
git commit -m "Describe what you completed"
git push
```

---

## D. Google Colab later
Do not start by maintaining two separate copies of the project.

First make the VS Code + GitHub workflow stable.
When a notebook needs cloud compute, clone the same GitHub repository into Colab.
Raw data can then be supplied from Google Drive.

We will configure that when you reach the modeling/tuning stage.

---

## E. What to work on now
Only this file:

`notebooks/01_Data_Integration_and_QC.ipynb`

Goal:
Complete Phase 1–6 and produce a clean modeling-base dataset.

When Notebook 01 is complete, proceed to:

`notebooks/02_EDA.ipynb`

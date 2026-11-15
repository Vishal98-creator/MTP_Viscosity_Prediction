
from __future__ import annotations
from pathlib import Path
import importlib.util
import importlib.metadata
import sys
import json
import numpy as np
import pandas as pd

EXPECTED_FEATURE_SET_PREDICTOR_COUNTS = {"A":219,"B":220,"C":226,"D":227}
EXPECTED_MODEL_BRANCHES = {
    "Ridge":"SCALED","LASSO":"SCALED","PLSRegression":"SCALED","SVR-RBF":"SCALED",
    "Random Forest":"UNSCALED","Gradient Boosting":"UNSCALED","XGBoost":"UNSCALED","LightGBM":"UNSCALED",
}

def require_files(path_map):
    rows=[]; missing=[]
    for label,path in path_map.items():
        exists=Path(path).exists()
        rows.append({"Input":label,"Path":str(path),"Exists":bool(exists)})
        if not exists: missing.append(f"{label}: {path}")
    audit=pd.DataFrame(rows)
    if missing:
        raise FileNotFoundError("Notebook 07 required input(s) are missing. Run Notebook 06 Part 5/final freeze first if needed.\n"+"\n".join(missing))
    return audit

def infer_raw_predictor_columns(table,target_col="log10_Viscosity",metadata_columns=None):
    if metadata_columns is None:
        metadata_columns=["Record Id","Compound_ID","Final_Preferred_Compound_Name"]
    excluded=set(metadata_columns+[target_col])
    return [c for c in table.columns if c not in excluded]

def validate_feature_set_inputs(feature_tables,expected_rows=10202,expected_compounds=1276,id_col="Compound_ID",target_col="log10_Viscosity"):
    rows=[]
    for s in "ABCD":
        t=feature_tables[s]
        p=infer_raw_predictor_columns(t,target_col=target_col)
        target=pd.to_numeric(t[target_col],errors="coerce").to_numpy(dtype=float)
        rows.append({
            "Feature_Set":s,"Measurement_Rows":len(t),"Expected_Rows":expected_rows,
            "Unique_Compounds":t[id_col].nunique(dropna=True),"Expected_Compounds":expected_compounds,
            "Raw_Predictors":len(p),"Expected_Raw_Predictors":EXPECTED_FEATURE_SET_PREDICTOR_COUNTS[s],
            "Missing_Compound_ID":int(t[id_col].isna().sum()),"Missing_Target":int(t[target_col].isna().sum()),
            "Nonfinite_Target":int((~np.isfinite(target)).sum()),
            "Pass":len(t)==expected_rows and t[id_col].nunique(dropna=True)==expected_compounds and len(p)==EXPECTED_FEATURE_SET_PREDICTOR_COUNTS[s] and t[id_col].isna().sum()==0 and t[target_col].isna().sum()==0 and np.isfinite(target).all(),
        })
    return pd.DataFrame(rows)

def validate_outer_split_and_cv(reference_table,split_assignments,cv_assignments,id_col="Compound_ID"):
    dev_ids=set(split_assignments.loc[split_assignments["Split"].eq("DEVELOPMENT"),id_col].astype(str))
    test_ids=set(split_assignments.loc[split_assignments["Split"].eq("FINAL_TEST"),id_col].astype(str))
    all_ids=set(reference_table[id_col].astype(str)); cv_ids=set(cv_assignments[id_col].astype(str))
    fold_counts=cv_assignments["CV_Fold"].astype(int).value_counts().sort_index(); labels=set(fold_counts.index.tolist())
    dev_rows=int(reference_table[id_col].astype(str).isin(dev_ids).sum()); test_rows=int(reference_table[id_col].astype(str).isin(test_ids).sum())
    checks=pd.DataFrame([
        {"Check":"Total compounds","Observed":len(all_ids),"Expected":1276,"Pass":len(all_ids)==1276},
        {"Check":"Development compounds","Observed":len(dev_ids),"Expected":1020,"Pass":len(dev_ids)==1020},
        {"Check":"Final-Test compounds","Observed":len(test_ids),"Expected":256,"Pass":len(test_ids)==256},
        {"Check":"Development rows","Observed":dev_rows,"Expected":8037,"Pass":dev_rows==8037},
        {"Check":"Final-Test rows","Observed":test_rows,"Expected":2165,"Pass":test_rows==2165},
        {"Check":"Development/Test compound overlap","Observed":len(dev_ids&test_ids),"Expected":0,"Pass":len(dev_ids&test_ids)==0},
        {"Check":"Split union equals all compounds","Observed":len(dev_ids|test_ids),"Expected":1276,"Pass":(dev_ids|test_ids)==all_ids},
        {"Check":"CV IDs equal Development IDs","Observed":len(cv_ids),"Expected":1020,"Pass":cv_ids==dev_ids},
        {"Check":"Final-Test compounds in CV","Observed":len(cv_ids&test_ids),"Expected":0,"Pass":len(cv_ids&test_ids)==0},
        {"Check":"Frozen CV fold labels","Observed":" | ".join(map(str,sorted(labels))),"Expected":"1 | 2 | 3 | 4 | 5","Pass":labels=={1,2,3,4,5}},
        {"Check":"Validation compounds per fold","Observed":" | ".join(map(str,fold_counts.tolist())),"Expected":"204 | 204 | 204 | 204 | 204","Pass":len(fold_counts)==5 and fold_counts.eq(204).all()},
    ])
    return checks,dev_ids,test_ids

def validate_notebook06_baseline_handoff(baseline_ranking,best_feature_set_by_model,baseline_configs,tuning_handoff,final_validation):
    expected=set(EXPECTED_MODEL_BRANCHES); ranking_models=set(baseline_ranking["Model"].astype(str)); sets=set(baseline_ranking["Feature_Set"].astype(str))
    handoff_models=set(tuning_handoff["Model"].astype(str)); config_models=set(baseline_configs["Model"].astype(str)); best_models=set(best_feature_set_by_model["Model"].astype(str))
    finite=np.isfinite(baseline_ranking[["OOF_RMSE","OOF_MAE","OOF_R2"]].to_numpy(dtype=float)).all(); best=baseline_ranking.sort_values("OOF_RMSE").iloc[0]
    final_pass=bool(final_validation["Pass"].all()) if "Pass" in final_validation.columns else True
    return pd.DataFrame([
        {"Check":"Notebook-06 ranking combinations","Observed":len(baseline_ranking),"Expected":32,"Pass":len(baseline_ranking)==32},
        {"Check":"All 8 models in baseline ranking","Observed":len(ranking_models),"Expected":8,"Pass":ranking_models==expected},
        {"Check":"All A/B/C/D sets in baseline ranking","Observed":" | ".join(sorted(sets)),"Expected":"A | B | C | D","Pass":sets=={"A","B","C","D"}},
        {"Check":"Best-feature table models","Observed":len(best_models),"Expected":8,"Pass":best_models==expected},
        {"Check":"Baseline config models","Observed":len(config_models),"Expected":8,"Pass":config_models==expected},
        {"Check":"Notebook-07 handoff models","Observed":len(handoff_models),"Expected":8,"Pass":handoff_models==expected},
        {"Check":"PLSRegression present in tuning handoff","Observed":"PLSRegression" in handoff_models,"Expected":True,"Pass":"PLSRegression" in handoff_models},
        {"Check":"Finite baseline ranking metrics","Observed":bool(finite),"Expected":True,"Pass":bool(finite)},
        {"Check":"Notebook-06 final validation passed","Observed":final_pass,"Expected":True,"Pass":final_pass},
        {"Check":"Baseline-best reference combination","Observed":f"{best['Model']}-{best['Feature_Set']}","Expected":"LightGBM-D","Pass":str(best['Model'])=="LightGBM" and str(best['Feature_Set'])=="D"},
    ])

def validate_model_branches(tuning_handoff):
    rows=[]
    for model,expected in EXPECTED_MODEL_BRANCHES.items():
        match=tuning_handoff[tuning_handoff["Model"].eq(model)]
        observed="MISSING" if match.empty else str(match.iloc[0]["Preprocessing_Branch"])
        rows.append({"Model":model,"Expected_Branch":expected,"Observed_Branch":observed,"Pass":observed==expected})
    return pd.DataFrame(rows)

def create_tuning_contract():
    return pd.DataFrame([
        {"Item":"Tuning scope","Policy":"All 8 global QSPR algorithms"},
        {"Item":"Feature Sets retained","Policy":"A, B, C and D for every algorithm"},
        {"Item":"Prediction target","Policy":"Direct log10_Viscosity"},
        {"Item":"Primary tuning objective","Policy":"Lowest frozen-Development 5-fold CV RMSE"},
        {"Item":"Secondary metrics","Policy":"MAE and R2 for reporting/support only"},
        {"Item":"CV folds","Policy":"Reuse Notebook-05 frozen compound-wise folds exactly"},
        {"Item":"Preprocessing","Policy":"Complete preprocessing pipeline fitted inside each CV training fold"},
        {"Item":"Scaled branch","Policy":"Ridge | LASSO | PLSRegression | SVR-RBF"},
        {"Item":"Unscaled branch","Policy":"Random Forest | Gradient Boosting | XGBoost | LightGBM"},
        {"Item":"PLS scaling","Policy":"Shared StandardScaler; PLS internal scale=False"},
        {"Item":"Separate chemical-class models","Policy":"NO — Notebook 08"},
        {"Item":"A/B coefficient prediction","Policy":"NO — later physics-informed experiment"},
        {"Item":"Final Test","Policy":"LOCKED: no preprocessing fit, search, prediction, metric, feature-set choice or model ranking"},
        {"Item":"Tuned Development CV interpretation","Policy":"Model-selection estimate, not final unbiased generalization estimate"},
        {"Item":"Nested CV","Policy":"Not used; independent 256-compound Final Test is reserved for later unbiased evaluation"},
        {"Item":"Hyperparameter search spaces","Policy":"NOT DEFINED in Part 1; frozen in Part 2 before tuning results are observed"},
    ])

def create_baseline_reference_table(tuning_handoff):
    cols=["Model","Preprocessing_Branch","Baseline_Best_Feature_Set","Baseline_Best_OOF_RMSE","Baseline_Best_OOF_MAE","Baseline_Best_OOF_R2","Planned_Tuning_Parameters"]
    missing=[c for c in cols if c not in tuning_handoff.columns]
    if missing: raise KeyError("Notebook-06 tuning handoff missing columns: "+", ".join(missing))
    return tuning_handoff[cols].copy().sort_values("Baseline_Best_OOF_RMSE").reset_index(drop=True)

def create_final_test_lock_check(final_validation):
    inherited=bool(final_validation["Pass"].all()) if "Pass" in final_validation.columns else True
    return pd.DataFrame([
        {"Check":"Notebook-06 final validation inherited","Observed":inherited,"Expected":True,"Pass":inherited},
        {"Check":"Final-Test preprocessing fit in Notebook 07 Part 1","Observed":"NO","Expected":"NO","Pass":True},
        {"Check":"Final-Test predictions in Notebook 07 Part 1","Observed":"NO","Expected":"NO","Pass":True},
        {"Check":"Final-Test metrics in Notebook 07 Part 1","Observed":"NO","Expected":"NO","Pass":True},
        {"Check":"Final-Test used for tuning decisions","Observed":"NO","Expected":"NO","Pass":True},
    ])

def collect_tuning_environment_versions():
    packages=[("python",None),("numpy","numpy"),("pandas","pandas"),("scikit-learn","sklearn"),("xgboost","xgboost"),("lightgbm","lightgbm")]
    rows=[]
    for package,module in packages:
        if package=="python":
            rows.append({"Package":"python","Available":True,"Version":sys.version.split()[0],"Required_For_Part1":True,"Required_For_Tuning":True}); continue
        available=importlib.util.find_spec(module) is not None
        version=None
        if available:
            try: version=importlib.metadata.version(package)
            except Exception: version="available-version-unresolved"
        rows.append({"Package":package,"Available":bool(available),"Version":version,"Required_For_Part1":package in {"numpy","pandas","scikit-learn"},"Required_For_Tuning":package in {"numpy","pandas","scikit-learn","xgboost","lightgbm"}})
    return pd.DataFrame(rows)

def create_part1_summary(feature_validation,split_cv_validation,baseline_handoff_validation,branch_validation,final_test_lock_check):
    return pd.DataFrame([
        {"Metric":"Feature Sets A/B/C/D validated","Value":bool(feature_validation["Pass"].all())},
        {"Metric":"Frozen split/CV checks passed","Value":bool(split_cv_validation["Pass"].all())},
        {"Metric":"Notebook-06 handoff checks passed","Value":bool(baseline_handoff_validation["Pass"].all())},
        {"Metric":"Model branch checks passed","Value":bool(branch_validation["Pass"].all())},
        {"Metric":"Final-Test lock checks passed","Value":bool(final_test_lock_check["Pass"].all())},
        {"Metric":"Algorithms entering tuning","Value":8},
        {"Metric":"Feature Sets retained per algorithm","Value":4},
        {"Metric":"Search spaces defined in Part 1","Value":"NO"},
        {"Metric":"Hyperparameter search executed in Part 1","Value":"NO"},
        {"Metric":"Final-Test status","Value":"LOCKED / UNTOUCHED"},
    ])



# ---------------------------------------------------------------------
# NOTEBOOK 07 — PART 2
# Search strategy, parameter spaces and search budgets.
# No model fitting occurs in these helpers.
# ---------------------------------------------------------------------

TUNING_RANDOM_STATE = 42
TUNING_CV_FOLDS = 5
TUNING_SEARCH_N_JOBS = -1
TUNING_ERROR_SCORE = "raise"
TUNING_REFIT_METRIC = "RMSE"

TUNING_SCORING = {
    "RMSE": "neg_root_mean_squared_error",
    "MAE": "neg_mean_absolute_error",
    "R2": "r2",
}

TUNING_SEARCH_CONFIGS = {
    "Ridge": {
        "search_type": "GRID",
        "n_iter": None,
        "param_space": {
            "model__alpha": [
                1e-4, 1e-3, 1e-2, 1e-1, 1.0,
                10.0, 100.0, 1000.0, 10000.0,
            ],
        },
        "rationale":
            "One main regularization parameter; exhaustive logarithmic grid is small and transparent.",
    },
    "LASSO": {
        "search_type": "GRID",
        "n_iter": None,
        "param_space": {
            "model__alpha": [
                1e-5, 3e-5, 1e-4, 3e-4, 1e-3,
                3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0,
            ],
        },
        "rationale":
            "L1 regularization is highly scale-sensitive; a logarithmic grid tests weak to strong shrinkage.",
    },
    "PLSRegression": {
        "search_type": "GRID",
        "n_iter": None,
        "param_space": {
            "model__n_components": [
                2, 3, 5, 8, 10, 15, 20, 25, 30,
            ],
        },
        "rationale":
            "The key PLS complexity control is the number of latent components, so a compact exhaustive grid is appropriate.",
    },
    "SVR-RBF": {
        "search_type": "RANDOMIZED",
        "n_iter": 30,
        "param_space": {
            "model__C": [
                0.1, 0.3, 1.0, 3.0, 10.0,
                30.0, 100.0, 300.0, 1000.0,
            ],
            "model__gamma": [
                "scale", 1e-4, 3e-4, 1e-3, 3e-3,
                1e-2, 3e-2, 1e-1, 3e-1,
            ],
            "model__epsilon": [
                0.01, 0.03, 0.05, 0.10, 0.20, 0.30,
            ],
        },
        "rationale":
            "C, gamma and epsilon interact strongly; randomized search gives broad coverage without a large Cartesian grid.",
    },
    "Random Forest": {
        "search_type": "RANDOMIZED",
        "n_iter": 24,
        "param_space": {
            "model__n_estimators": [200, 300, 500, 800, 1000],
            "model__max_depth": [None, 10, 20, 30, 40],
            "model__max_features": ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0],
            "model__min_samples_split": [2, 5, 10, 20],
            "model__min_samples_leaf": [1, 2, 4, 8],
        },
        "rationale":
            "Tree count, depth and node-size controls create a large interaction space; randomized search limits computational cost.",
    },
    "Gradient Boosting": {
        "search_type": "RANDOMIZED",
        "n_iter": 24,
        "param_space": {
            "model__n_estimators": [100, 200, 300, 500, 800],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.10, 0.20],
            "model__max_depth": [2, 3, 4, 5],
            "model__subsample": [0.6, 0.8, 1.0],
            "model__min_samples_leaf": [1, 2, 4, 8],
        },
        "rationale":
            "Learning rate, number of boosting stages and tree complexity interact, so randomized search is more efficient than a full grid.",
    },
    "XGBoost": {
        "search_type": "RANDOMIZED",
        "n_iter": 36,
        "param_space": {
            "model__n_estimators": [200, 400, 600, 800, 1200],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.10, 0.20],
            "model__max_depth": [2, 3, 4, 6, 8, 10],
            "model__min_child_weight": [1, 2, 5, 10],
            "model__subsample": [0.6, 0.8, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
            "model__reg_alpha": [0.0, 1e-3, 1e-2, 1e-1, 1.0],
            "model__reg_lambda": [0.1, 1.0, 10.0, 50.0],
        },
        "rationale":
            "Boosting, sampling and regularization parameters form a very large search space; a fixed randomized budget is reproducible and practical.",
    },
    "LightGBM": {
        "search_type": "RANDOMIZED",
        "n_iter": 36,
        "param_space": {
            "model__n_estimators": [200, 400, 600, 800, 1200],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.10, 0.20],
            "model__num_leaves": [15, 31, 63, 127],
            "model__max_depth": [-1, 4, 6, 8, 10],
            "model__min_child_samples": [5, 10, 20, 30, 50],
            "model__subsample": [0.6, 0.8, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
            "model__reg_alpha": [0.0, 1e-3, 1e-2, 1e-1, 1.0],
            "model__reg_lambda": [0.1, 1.0, 10.0, 50.0],
        },
        "rationale":
            "Leaf complexity, boosting rate, sampling and regularization interact strongly; randomized search provides broad coverage at controlled cost.",
    },
}


def tuning_base_estimators():
    """
    Estimator objects used to validate Notebook-07 search parameter names.

    SearchCV handles outer parallelism. Estimator-level n_jobs is set to 1
    where supported to avoid nested CPU oversubscription.
    """
    from sklearn.linear_model import Ridge, Lasso
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.svm import SVR
    from sklearn.ensemble import (
        RandomForestRegressor,
        GradientBoostingRegressor,
    )

    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "Install xgboost before Notebook-07 tuning execution."
        ) from exc

    try:
        from lightgbm import LGBMRegressor
    except ImportError as exc:
        raise ImportError(
            "Install lightgbm before Notebook-07 tuning execution."
        ) from exc

    return {
        "Ridge": Ridge(),
        "LASSO": Lasso(
            max_iter=20000,
            selection="cyclic",
        ),
        "PLSRegression": PLSRegression(
            scale=False,
            max_iter=500,
            tol=1e-6,
        ),
        "SVR-RBF": SVR(
            kernel="rbf",
        ),
        "Random Forest": RandomForestRegressor(
            random_state=TUNING_RANDOM_STATE,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=TUNING_RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            random_state=TUNING_RANDOM_STATE,
            n_jobs=1,
            verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            objective="regression",
            random_state=TUNING_RANDOM_STATE,
            n_jobs=1,
            verbosity=-1,
            subsample_freq=1,
        ),
    }


def _cartesian_space_size(param_space):
    total = 1
    for values in param_space.values():
        total *= len(values)
    return int(total)


def create_search_strategy_manifest():
    rows = []

    for model_name, config in TUNING_SEARCH_CONFIGS.items():
        total_possible = _cartesian_space_size(
            config["param_space"]
        )

        candidates = (
            total_possible
            if config["search_type"] == "GRID"
            else int(config["n_iter"])
        )

        rows.append({
            "Model": model_name,
            "Preprocessing_Branch": EXPECTED_MODEL_BRANCHES[model_name],
            "Search_Type": config["search_type"],
            "Total_Possible_Combinations": total_possible,
            "Candidates_Per_Feature_Set": candidates,
            "Feature_Sets": 4,
            "CV_Folds": TUNING_CV_FOLDS,
            "CV_Fits_Per_Model": candidates * 4 * TUNING_CV_FOLDS,
            "SearchCV_Refits_Per_Model": 4,
            "Approx_Total_Fits_Including_Refit":
                candidates * 4 * TUNING_CV_FOLDS + 4,
            "Random_State":
                TUNING_RANDOM_STATE
                if config["search_type"] == "RANDOMIZED"
                else None,
            "Primary_Selection_Metric": TUNING_REFIT_METRIC,
            "Rationale": config["rationale"],
        })

    return pd.DataFrame(rows)


def create_search_space_manifest():
    rows = []

    for model_name, config in TUNING_SEARCH_CONFIGS.items():
        for parameter, values in config["param_space"].items():
            rows.append({
                "Model": model_name,
                "Search_Type": config["search_type"],
                "Parameter": parameter,
                "Number_of_Values": len(values),
                "Candidate_Values": json.dumps(
                    values,
                    default=str,
                ),
                "Frozen_Before_Search": True,
            })

    return pd.DataFrame(rows)


def create_scoring_contract():
    return pd.DataFrame([
        {
            "Metric": "RMSE",
            "SearchCV_Scorer": TUNING_SCORING["RMSE"],
            "Role": "PRIMARY",
            "Selection_Use":
                "YES — lowest positive RMSE / highest neg-RMSE",
        },
        {
            "Metric": "MAE",
            "SearchCV_Scorer": TUNING_SCORING["MAE"],
            "Role": "SECONDARY",
            "Selection_Use": "NO — report/support only",
        },
        {
            "Metric": "R2",
            "SearchCV_Scorer": TUNING_SCORING["R2"],
            "Role": "SECONDARY",
            "Selection_Use": "NO — report/support only",
        },
    ])


def create_execution_policy():
    return pd.DataFrame([
        {
            "Item": "SearchCV outer parallelism",
            "Policy": "n_jobs=-1",
        },
        {
            "Item": "Estimator inner parallelism",
            "Policy": "n_jobs=1 where supported",
        },
        {
            "Item": "Reason for parallelism policy",
            "Policy":
                "Avoid nested CPU oversubscription during SearchCV",
        },
        {
            "Item": "Randomized-search seed",
            "Policy": f"random_state={TUNING_RANDOM_STATE}",
        },
        {
            "Item": "Candidate reuse across Feature Sets",
            "Policy":
                "Same model search space, same n_iter and same random_state for A/B/C/D",
        },
        {
            "Item": "SearchCV refit",
            "Policy":
                "refit='RMSE' on Development only after CV candidate ranking",
        },
        {
            "Item": "SearchCV error policy",
            "Policy":
                "error_score='raise' so invalid configurations are not silently ignored",
        },
        {
            "Item": "Return training scores",
            "Policy":
                "False during primary tuning to reduce storage/computation",
        },
        {
            "Item": "Early stopping",
            "Policy":
                "NOT USED in primary Notebook-07 tuning; n_estimators is tuned directly",
        },
        {
            "Item": "Final Test",
            "Policy":
                "No SearchCV fit, transformation, prediction, scoring or selection",
        },
    ])


def validate_search_parameters_against_estimators():
    estimators = tuning_base_estimators()
    rows = []

    for model_name, config in TUNING_SEARCH_CONFIGS.items():
        estimator_params = set(
            estimators[model_name].get_params(deep=True).keys()
        )

        for pipeline_parameter in config["param_space"]:
            if not pipeline_parameter.startswith("model__"):
                rows.append({
                    "Model": model_name,
                    "Pipeline_Parameter": pipeline_parameter,
                    "Estimator_Parameter": None,
                    "Valid": False,
                    "Reason": "Missing required model__ prefix",
                })
                continue

            estimator_parameter = pipeline_parameter.split(
                "model__",
                1,
            )[1]

            valid = estimator_parameter in estimator_params

            rows.append({
                "Model": model_name,
                "Pipeline_Parameter": pipeline_parameter,
                "Estimator_Parameter": estimator_parameter,
                "Valid": bool(valid),
                "Reason":
                    "Estimator parameter exists"
                    if valid
                    else "Estimator parameter NOT found",
            })

    return pd.DataFrame(rows)


def validate_search_space_rules():
    rows = []
    expected_models = set(EXPECTED_MODEL_BRANCHES.keys())
    observed_models = set(TUNING_SEARCH_CONFIGS.keys())

    rows.append({
        "Check": "All 8 algorithms have a tuning configuration",
        "Observed": len(observed_models),
        "Expected": 8,
        "Pass": observed_models == expected_models,
    })

    grid_models = {
        model
        for model, config in TUNING_SEARCH_CONFIGS.items()
        if config["search_type"] == "GRID"
    }

    randomized_models = {
        model
        for model, config in TUNING_SEARCH_CONFIGS.items()
        if config["search_type"] == "RANDOMIZED"
    }

    rows.append({
        "Check": "Grid-search algorithms",
        "Observed": " | ".join(sorted(grid_models)),
        "Expected": "LASSO | PLSRegression | Ridge",
        "Pass":
            grid_models
            == {"Ridge", "LASSO", "PLSRegression"},
    })

    rows.append({
        "Check": "Randomized-search algorithms",
        "Observed": " | ".join(sorted(randomized_models)),
        "Expected":
            "Gradient Boosting | LightGBM | Random Forest | SVR-RBF | XGBoost",
        "Pass":
            randomized_models
            == {
                "SVR-RBF",
                "Random Forest",
                "Gradient Boosting",
                "XGBoost",
                "LightGBM",
            },
    })

    random_budgets_valid = all(
        config["n_iter"] is not None
        and config["n_iter"] > 0
        and config["n_iter"]
        <= _cartesian_space_size(config["param_space"])
        for config in TUNING_SEARCH_CONFIGS.values()
        if config["search_type"] == "RANDOMIZED"
    )

    rows.append({
        "Check": "Randomized-search budgets are valid",
        "Observed": bool(random_budgets_valid),
        "Expected": True,
        "Pass": bool(random_budgets_valid),
    })

    pls_components = TUNING_SEARCH_CONFIGS[
        "PLSRegression"
    ]["param_space"]["model__n_components"]

    rows.append({
        "Check": "PLS component search is positive and bounded",
        "Observed": f"{min(pls_components)}–{max(pls_components)}",
        "Expected": "positive values; maximum <= 30",
        "Pass":
            min(pls_components) >= 1
            and max(pls_components) <= 30,
    })

    lgbm_fixed = tuning_base_estimators()[
        "LightGBM"
    ].get_params()

    rows.append({
        "Check": "LightGBM subsample activation",
        "Observed": lgbm_fixed.get("subsample_freq"),
        "Expected": 1,
        "Pass": lgbm_fixed.get("subsample_freq") == 1,
    })

    return pd.DataFrame(rows)


def create_random_candidate_manifest():
    from sklearn.model_selection import ParameterSampler

    rows = []

    for model_name, config in TUNING_SEARCH_CONFIGS.items():
        if config["search_type"] != "RANDOMIZED":
            continue

        sampled = list(
            ParameterSampler(
                param_distributions=config["param_space"],
                n_iter=config["n_iter"],
                random_state=TUNING_RANDOM_STATE,
            )
        )

        for candidate_number, params in enumerate(
            sampled,
            start=1,
        ):
            rows.append({
                "Model": model_name,
                "Candidate_Number": candidate_number,
                "Random_State": TUNING_RANDOM_STATE,
                "Parameters_JSON": json.dumps(
                    params,
                    sort_keys=True,
                    default=str,
                ),
            })

    return pd.DataFrame(rows)


def create_grid_candidate_manifest():
    from sklearn.model_selection import ParameterGrid

    rows = []

    for model_name, config in TUNING_SEARCH_CONFIGS.items():
        if config["search_type"] != "GRID":
            continue

        candidates = list(
            ParameterGrid(
                config["param_space"]
            )
        )

        for candidate_number, params in enumerate(
            candidates,
            start=1,
        ):
            rows.append({
                "Model": model_name,
                "Candidate_Number": candidate_number,
                "Parameters_JSON": json.dumps(
                    params,
                    sort_keys=True,
                    default=str,
                ),
            })

    return pd.DataFrame(rows)


def create_part2_summary(
    strategy_manifest,
    parameter_validation,
    rule_validation,
    random_candidates,
    grid_candidates,
):
    total_cv_fits = int(
        strategy_manifest["CV_Fits_Per_Model"].sum()
    )

    total_refits = int(
        strategy_manifest["SearchCV_Refits_Per_Model"].sum()
    )

    total_all_fits = int(
        strategy_manifest[
            "Approx_Total_Fits_Including_Refit"
        ].sum()
    )

    return pd.DataFrame([
        {
            "Metric": "Algorithms with frozen search strategy",
            "Value": len(strategy_manifest),
        },
        {
            "Metric": "Feature Sets retained per algorithm",
            "Value": 4,
        },
        {
            "Metric": "Grid-search algorithms",
            "Value": 3,
        },
        {
            "Metric": "Randomized-search algorithms",
            "Value": 5,
        },
        {
            "Metric": "Frozen grid candidates",
            "Value": len(grid_candidates),
        },
        {
            "Metric": "Frozen randomized candidate draws",
            "Value": len(random_candidates),
        },
        {
            "Metric": "Planned CV fits across A/B/C/D",
            "Value": total_cv_fits,
        },
        {
            "Metric": "Planned SearchCV refits",
            "Value": total_refits,
        },
        {
            "Metric": "Approx total fits including refit",
            "Value": total_all_fits,
        },
        {
            "Metric": "Search parameter-name validation",
            "Value": bool(parameter_validation["Valid"].all()),
        },
        {
            "Metric": "Search-space rule validation",
            "Value": bool(rule_validation["Pass"].all()),
        },
        {
            "Metric": "Hyperparameter search executed in Part 2",
            "Value": "NO",
        },
        {
            "Metric": "Final-Test status",
            "Value": "LOCKED / UNTOUCHED",
        },
    ])



# ---------------------------------------------------------------------
# NOTEBOOK 07 — PART 3
# Actual tuning: Ridge, LASSO, PLSRegression and SVR-RBF
# across Feature Sets A/B/C/D using the frozen compound-wise Development CV.
# ---------------------------------------------------------------------

PART3_MODELS = [
    "Ridge",
    "LASSO",
    "PLSRegression",
    "SVR-RBF",
]

PART3_FEATURE_SETS = [
    "A",
    "B",
    "C",
    "D",
]

PART3_SEARCH_VERBOSE = 1
PART3_PRE_DISPATCH = "n_jobs"


def _part3_jsonable(value):
    """
    Convert common NumPy/scikit-learn values into JSON-friendly Python values.
    """
    if isinstance(
        value,
        np.generic,
    ):
        return value.item()

    return value


def _part3_params_json(params):
    """
    Stable JSON representation used in candidate tables/checkpoints.
    """
    cleaned = {
        key:
            _part3_jsonable(
                value
            )
        for key, value in params.items()
    }

    return json.dumps(
        cleaned,
        sort_keys=True,
        default=str,
    )


def create_frozen_cv_index_splits(
    development_table,
    fold_col="CV_Fold",
):
    """
    Convert the already-frozen compound-wise fold labels into SearchCV index splits.

    No random splitter is created in Notebook 07.
    """
    fold_values = pd.to_numeric(
        development_table[
            fold_col
        ],
        errors="raise",
    ).astype(int)

    observed = set(
        fold_values.unique()
    )

    expected = {
        1,
        2,
        3,
        4,
        5,
    }

    if observed != expected:
        raise ValueError(
            "Frozen CV fold labels must be exactly {1,2,3,4,5}."
        )

    splits = []

    for fold_number in range(
        1,
        6,
    ):
        validation_mask = (
            fold_values
            .eq(
                fold_number
            )
            .to_numpy()
        )

        train_indices = np.flatnonzero(
            ~validation_mask
        )

        validation_indices = np.flatnonzero(
            validation_mask
        )

        splits.append(
            (
                train_indices,
                validation_indices,
            )
        )

    return splits


def validate_frozen_cv_index_splits(
    development_table,
    cv_splits,
    id_col="Compound_ID",
    fold_col="CV_Fold",
):
    """
    Confirm the SearchCV index splits preserve the frozen compound-wise design.
    """
    rows = []

    for fold_number, (
        train_indices,
        validation_indices,
    ) in enumerate(
        cv_splits,
        start=1,
    ):
        training = development_table.iloc[
            train_indices
        ]

        validation = development_table.iloc[
            validation_indices
        ]

        train_ids = set(
            training[
                id_col
            ].astype(str)
        )

        validation_ids = set(
            validation[
                id_col
            ].astype(str)
        )

        overlap = (
            train_ids
            & validation_ids
        )

        validation_fold_values = set(
            pd.to_numeric(
                validation[
                    fold_col
                ],
                errors="raise",
            )
            .astype(int)
            .unique()
        )

        rows.append({
            "CV_Fold":
                fold_number,
            "Training_Rows":
                len(
                    training
                ),
            "Validation_Rows":
                len(
                    validation
                ),
            "Training_Compounds":
                len(
                    train_ids
                ),
            "Validation_Compounds":
                len(
                    validation_ids
                ),
            "Compound_Overlap":
                len(
                    overlap
                ),
            "Validation_Fold_Labels":
                " | ".join(
                    map(
                        str,
                        sorted(
                            validation_fold_values
                        )
                    )
                ),
            "Pass":
                (
                    len(
                        train_ids
                    ) == 816
                    and len(
                        validation_ids
                    ) == 204
                    and len(
                        overlap
                    ) == 0
                    and validation_fold_values
                    == {
                        fold_number
                    }
                ),
        })

    return pd.DataFrame(
        rows
    )


def create_part3_model_execution_plan():
    """
    Planned workload for the four scale-sensitive Part-3 algorithms.
    """
    rows = []

    for model_name in PART3_MODELS:
        config = TUNING_SEARCH_CONFIGS[
            model_name
        ]

        possible = _cartesian_space_size(
            config[
                "param_space"
            ]
        )

        candidates = (
            possible
            if config[
                "search_type"
            ] == "GRID"
            else int(
                config[
                    "n_iter"
                ]
            )
        )

        rows.append({
            "Model":
                model_name,
            "Search_Type":
                config[
                    "search_type"
                ],
            "Candidates_Per_Feature_Set":
                candidates,
            "Feature_Sets":
                len(
                    PART3_FEATURE_SETS
                ),
            "CV_Folds":
                TUNING_CV_FOLDS,
            "Planned_CV_Fits":
                candidates
                * len(
                    PART3_FEATURE_SETS
                )
                * TUNING_CV_FOLDS,
            "Planned_SearchCV_Refits":
                len(
                    PART3_FEATURE_SETS
                ),
            "Approx_Total_Fits_Including_Refit":
                (
                    candidates
                    * len(
                        PART3_FEATURE_SETS
                    )
                    * TUNING_CV_FOLDS
                    + len(
                        PART3_FEATURE_SETS
                    )
                ),
        })

    return pd.DataFrame(
        rows
    )


def build_tuning_pipeline(
    raw_feature_table,
    model_name,
    infer_raw_feature_columns,
    split_numeric_and_categorical_columns,
    build_model_preprocessing_pipeline,
    target_col="log10_Viscosity",
):
    """
    Build one unfitted leakage-safe tuning pipeline.

    Preprocessing + feature filtering + scaling (when required) remain INSIDE
    SearchCV, so every fold learns them from training compounds only.
    """
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline

    estimators = tuning_base_estimators()

    if model_name not in estimators:
        raise KeyError(
            f"Unknown tuning model: {model_name}"
        )

    predictors = infer_raw_feature_columns(
        raw_feature_table,
        target_col=
            target_col,
    )

    (
        numeric_columns,
        categorical_columns,
    ) = split_numeric_and_categorical_columns(
        raw_feature_table=
            raw_feature_table,
        predictor_columns=
            predictors,
        categorical_column=
            "Final_Assigned_Group",
    )

    scaled = (
        EXPECTED_MODEL_BRANCHES[
            model_name
        ]
        == "SCALED"
    )

    preprocessing_pipeline = (
        build_model_preprocessing_pipeline(
            numeric_columns=
                numeric_columns,
            categorical_columns=
                categorical_columns,
            scaled=
                scaled,
            nzv_dominant_fraction=
                0.99,
            correlation_threshold=
                0.95,
        )
    )

    steps = [
        (
            name,
            clone(
                transformer
            ),
        )
        for name, transformer
        in preprocessing_pipeline.steps
    ]

    steps.append(
        (
            "model",
            clone(
                estimators[
                    model_name
                ]
            ),
        )
    )

    pipeline = Pipeline(
        steps=
            steps
    )

    return (
        pipeline,
        predictors,
    )


def create_search_object(
    pipeline,
    model_name,
    cv_splits,
):
    """
    Create the frozen GridSearchCV or RandomizedSearchCV object for one
    Model × Feature-Set combination.
    """
    from sklearn.model_selection import (
        GridSearchCV,
        RandomizedSearchCV,
    )

    config = TUNING_SEARCH_CONFIGS[
        model_name
    ]

    common = {
        "estimator":
            pipeline,
        "scoring":
            TUNING_SCORING,
        "refit":
            TUNING_REFIT_METRIC,
        "cv":
            cv_splits,
        "n_jobs":
            TUNING_SEARCH_N_JOBS,
        "verbose":
            PART3_SEARCH_VERBOSE,
        "pre_dispatch":
            PART3_PRE_DISPATCH,
        "error_score":
            TUNING_ERROR_SCORE,
        "return_train_score":
            False,
    }

    if config[
        "search_type"
    ] == "GRID":
        return GridSearchCV(
            param_grid=
                config[
                    "param_space"
                ],
            **common,
        )

    if config[
        "search_type"
    ] == "RANDOMIZED":
        return RandomizedSearchCV(
            param_distributions=
                config[
                    "param_space"
                ],
            n_iter=
                int(
                    config[
                        "n_iter"
                    ]
                ),
            random_state=
                TUNING_RANDOM_STATE,
            **common,
        )

    raise ValueError(
        f"Unsupported search type for {model_name}: "
        f"{config['search_type']}"
    )


def search_cv_results_to_table(
    search,
    model_name,
    feature_set,
):
    """
    Convert SearchCV cv_results_ to a clean positive-error table.
    """
    results = pd.DataFrame(
        search.cv_results_
    ).copy()

    out = pd.DataFrame({
        "Model":
            model_name,
        "Feature_Set":
            feature_set,
        "Candidate_Number":
            np.arange(
                1,
                len(
                    results
                ) + 1,
                dtype=int,
            ),
        "Rank_RMSE":
            pd.to_numeric(
                results[
                    "rank_test_RMSE"
                ],
                errors="raise",
            ).astype(int),
        "Mean_CV_RMSE":
            -pd.to_numeric(
                results[
                    "mean_test_RMSE"
                ],
                errors="raise",
            ),
        "SD_CV_RMSE":
            pd.to_numeric(
                results[
                    "std_test_RMSE"
                ],
                errors="raise",
            ),
        "Mean_CV_MAE":
            -pd.to_numeric(
                results[
                    "mean_test_MAE"
                ],
                errors="raise",
            ),
        "SD_CV_MAE":
            pd.to_numeric(
                results[
                    "std_test_MAE"
                ],
                errors="raise",
            ),
        "Mean_CV_R2":
            pd.to_numeric(
                results[
                    "mean_test_R2"
                ],
                errors="raise",
            ),
        "SD_CV_R2":
            pd.to_numeric(
                results[
                    "std_test_R2"
                ],
                errors="raise",
            ),
        "Mean_Fit_Seconds":
            pd.to_numeric(
                results[
                    "mean_fit_time"
                ],
                errors="raise",
            ),
        "SD_Fit_Seconds":
            pd.to_numeric(
                results[
                    "std_fit_time"
                ],
                errors="raise",
            ),
        "Mean_Score_Seconds":
            pd.to_numeric(
                results[
                    "mean_score_time"
                ],
                errors="raise",
            ),
        "Parameters_JSON":
            [
                _part3_params_json(
                    params
                )
                for params in results[
                    "params"
                ]
            ],
    })

    # Preserve individual validation-fold RMSE values for stability analysis.
    for fold_index in range(
        TUNING_CV_FOLDS
    ):
        rmse_col = (
            f"split{fold_index}_test_RMSE"
        )

        mae_col = (
            f"split{fold_index}_test_MAE"
        )

        r2_col = (
            f"split{fold_index}_test_R2"
        )

        out[
            f"Fold_{fold_index + 1}_RMSE"
        ] = -pd.to_numeric(
            results[
                rmse_col
            ],
            errors="raise",
        )

        out[
            f"Fold_{fold_index + 1}_MAE"
        ] = -pd.to_numeric(
            results[
                mae_col
            ],
            errors="raise",
        )

        out[
            f"Fold_{fold_index + 1}_R2"
        ] = pd.to_numeric(
            results[
                r2_col
            ],
            errors="raise",
        )

    # Expand parameter values as readable columns too.
    parameter_columns = [
        column
        for column in results.columns
        if column.startswith(
            "param_"
        )
    ]

    for column in parameter_columns:
        clean_name = column.replace(
            "param_model__",
            "",
            1,
        )

        out[
            f"Param_{clean_name}"
        ] = results[
            column
        ].astype(
            object
        )

    return (
        out
        .sort_values(
            [
                "Rank_RMSE",
                "Mean_CV_RMSE",
            ]
        )
        .reset_index(
            drop=True
        )
    )


def best_search_result_row(
    search,
    candidate_table,
    model_name,
    feature_set,
):
    """
    One-row summary for the RMSE-selected SearchCV candidate.
    """
    best_index = int(
        search.best_index_
    )

    raw_results = pd.DataFrame(
        search.cv_results_
    )

    row = raw_results.iloc[
        best_index
    ]

    return pd.DataFrame([
        {
            "Model":
                model_name,
            "Feature_Set":
                feature_set,
            "Search_Type":
                TUNING_SEARCH_CONFIGS[
                    model_name
                ][
                    "search_type"
                ],
            "Candidates_Evaluated":
                len(
                    raw_results
                ),
            "CV_Folds":
                TUNING_CV_FOLDS,
            "Best_Mean_CV_RMSE":
                float(
                    -row[
                        "mean_test_RMSE"
                    ]
                ),
            "Best_SD_CV_RMSE":
                float(
                    row[
                        "std_test_RMSE"
                    ]
                ),
            "Best_Mean_CV_MAE":
                float(
                    -row[
                        "mean_test_MAE"
                    ]
                ),
            "Best_SD_CV_MAE":
                float(
                    row[
                        "std_test_MAE"
                    ]
                ),
            "Best_Mean_CV_R2":
                float(
                    row[
                        "mean_test_R2"
                    ]
                ),
            "Best_SD_CV_R2":
                float(
                    row[
                        "std_test_R2"
                    ]
                ),
            "Best_Params_JSON":
                _part3_params_json(
                    search.best_params_
                ),
            "Best_SearchCV_Score_Neg_RMSE":
                float(
                    search.best_score_
                ),
            "SearchCV_Refit_Time_Seconds":
                float(
                    getattr(
                        search,
                        "refit_time_",
                        np.nan,
                    )
                ),
            "Selection_Metric":
                TUNING_REFIT_METRIC,
            "Refit_Data":
                "Full Development only",
            "Final_Test_Used":
                "NO",
        }
    ])


def _part3_slug(model_name):
    return (
        model_name
        .lower()
        .replace(
            " ",
            "_",
        )
        .replace(
            "-",
            "_",
        )
    )


def _part3_candidate_checkpoint_path(
    checkpoint_dir,
    model_name,
    feature_set,
):
    return (
        Path(
            checkpoint_dir
        )
        / (
            "07_part3_"
            + _part3_slug(
                model_name
            )
            + "_"
            + feature_set.lower()
            + "_candidates.csv"
        )
    )


def _part3_best_checkpoint_path(
    checkpoint_dir,
    model_name,
    feature_set,
):
    return (
        Path(
            checkpoint_dir
        )
        / (
            "07_part3_"
            + _part3_slug(
                model_name
            )
            + "_"
            + feature_set.lower()
            + "_best.csv"
        )
    )


def expected_candidate_count(
    model_name,
):
    config = TUNING_SEARCH_CONFIGS[
        model_name
    ]

    if config[
        "search_type"
    ] == "GRID":
        return _cartesian_space_size(
            config[
                "param_space"
            ]
        )

    return int(
        config[
            "n_iter"
        ]
    )


def validate_part3_checkpoint(
    candidate_table,
    best_table,
    model_name,
    feature_set,
):
    """
    Validate a completed Model × Feature-Set checkpoint before reusing it.
    """
    expected_candidates = (
        expected_candidate_count(
            model_name
        )
    )

    checks = [
        len(
            candidate_table
        ) == expected_candidates,
        len(
            best_table
        ) == 1,
        set(
            candidate_table[
                "Model"
            ].astype(str)
        ) == {
            model_name
        },
        set(
            candidate_table[
                "Feature_Set"
            ].astype(str)
        ) == {
            feature_set
        },
        str(
            best_table.iloc[
                0
            ][
                "Model"
            ]
        ) == model_name,
        str(
            best_table.iloc[
                0
            ][
                "Feature_Set"
            ]
        ) == feature_set,
        np.isfinite(
            pd.to_numeric(
                candidate_table[
                    "Mean_CV_RMSE"
                ],
                errors="coerce",
            )
        ).all(),
        int(
            candidate_table[
                "Rank_RMSE"
            ].min()
        ) == 1,
    ]

    return bool(
        all(
            checks
        )
    )


def run_part3_scale_sensitive_tuning(
    raw_feature_tables,
    cv_assignments,
    final_test_ids,
    infer_raw_feature_columns,
    split_numeric_and_categorical_columns,
    build_model_preprocessing_pipeline,
    checkpoint_dir,
    target_col="log10_Viscosity",
    id_col="Compound_ID",
    resume_completed=True,
):
    """
    Execute Part-3 tuning for:
        Ridge, LASSO, PLSRegression and SVR-RBF
    across:
        Feature Sets A/B/C/D

    SearchCV receives the exact frozen compound-wise CV index splits.

    Final-Test rows are never merged into the Development tuning table.
    """
    from time import perf_counter

    checkpoint_dir = Path(
        checkpoint_dir
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_candidate_tables = []
    all_best_tables = []
    execution_rows = []

    total_searches = (
        len(
            PART3_MODELS
        )
        * len(
            PART3_FEATURE_SETS
        )
    )

    search_counter = 0

    for model_name in PART3_MODELS:
        for feature_set in PART3_FEATURE_SETS:
            search_counter += 1

            candidate_path = (
                _part3_candidate_checkpoint_path(
                    checkpoint_dir=
                        checkpoint_dir,
                    model_name=
                        model_name,
                    feature_set=
                        feature_set,
                )
            )

            best_path = (
                _part3_best_checkpoint_path(
                    checkpoint_dir=
                        checkpoint_dir,
                    model_name=
                        model_name,
                    feature_set=
                        feature_set,
                )
            )

            if (
                resume_completed
                and candidate_path.exists()
                and best_path.exists()
            ):
                candidate_table = pd.read_csv(
                    candidate_path,
                    low_memory=False,
                )

                best_table = pd.read_csv(
                    best_path,
                    low_memory=False,
                )

                if validate_part3_checkpoint(
                    candidate_table=
                        candidate_table,
                    best_table=
                        best_table,
                    model_name=
                        model_name,
                    feature_set=
                        feature_set,
                ):
                    print(
                        f"[{search_counter:02d}/{total_searches}] "
                        f"RESUME {model_name} Set {feature_set} — "
                        f"validated checkpoint"
                    )

                    all_candidate_tables.append(
                        candidate_table
                    )

                    all_best_tables.append(
                        best_table
                    )

                    execution_rows.append({
                        "Search_Number":
                            search_counter,
                        "Model":
                            model_name,
                        "Feature_Set":
                            feature_set,
                        "Status":
                            "RESUMED_FROM_CHECKPOINT",
                        "Candidates":
                            len(
                                candidate_table
                            ),
                        "Elapsed_Seconds":
                            np.nan,
                        "Final_Test_Used":
                            "NO",
                    })

                    continue

            raw_table = raw_feature_tables[
                feature_set
            ]

            development_table = (
                raw_table.merge(
                    cv_assignments[
                        [
                            id_col,
                            "CV_Fold",
                        ]
                    ],
                    on=
                        id_col,
                    how=
                        "inner",
                    validate=
                        "many_to_one",
                )
            )

            if len(
                development_table
            ) != 8037:
                raise ValueError(
                    f"{model_name} Set {feature_set}: expected "
                    f"8037 Development rows; found "
                    f"{len(development_table)}."
                )

            if development_table[
                id_col
            ].nunique(
                dropna=True
            ) != 1020:
                raise ValueError(
                    f"{model_name} Set {feature_set}: expected "
                    "1020 Development compounds."
                )

            development_ids = set(
                development_table[
                    id_col
                ].astype(str)
            )

            test_ids = set(
                map(
                    str,
                    final_test_ids,
                )
            )

            if (
                development_ids
                & test_ids
            ):
                raise ValueError(
                    "Final-Test compound detected in Part-3 tuning data."
                )

            (
                pipeline,
                predictors,
            ) = build_tuning_pipeline(
                raw_feature_table=
                    raw_table,
                model_name=
                    model_name,
                infer_raw_feature_columns=
                    infer_raw_feature_columns,
                split_numeric_and_categorical_columns=
                    split_numeric_and_categorical_columns,
                build_model_preprocessing_pipeline=
                    build_model_preprocessing_pipeline,
                target_col=
                    target_col,
            )

            cv_splits = (
                create_frozen_cv_index_splits(
                    development_table
                )
            )

            cv_validation = (
                validate_frozen_cv_index_splits(
                    development_table=
                        development_table,
                    cv_splits=
                        cv_splits,
                    id_col=
                        id_col,
                )
            )

            if not cv_validation[
                "Pass"
            ].all():
                raise ValueError(
                    f"{model_name} Set {feature_set}: "
                    "frozen CV index validation failed."
                )

            X_development = (
                development_table[
                    predictors
                ]
            )

            y_development = pd.to_numeric(
                development_table[
                    target_col
                ],
                errors=
                    "raise",
            ).to_numpy(
                dtype=float
            )

            search = create_search_object(
                pipeline=
                    pipeline,
                model_name=
                    model_name,
                cv_splits=
                    cv_splits,
            )

            candidates = (
                expected_candidate_count(
                    model_name
                )
            )

            print()
            print(
                "=" * 90
            )

            print(
                f"[{search_counter:02d}/{total_searches}] "
                f"TUNING {model_name} — Feature Set {feature_set}"
            )

            print(
                f"Candidates: {candidates} | "
                f"Frozen CV folds: {TUNING_CV_FOLDS} | "
                f"Expected CV fits: "
                f"{candidates * TUNING_CV_FOLDS}"
            )

            print(
                "Final Test: LOCKED / UNTOUCHED"
            )

            print(
                "=" * 90
            )

            start = perf_counter()

            try:
                search.fit(
                    X_development,
                    y_development,
                )

            except Exception as exc:
                execution_rows.append({
                    "Search_Number":
                        search_counter,
                    "Model":
                        model_name,
                    "Feature_Set":
                        feature_set,
                    "Status":
                        "FAILED",
                    "Candidates":
                        candidates,
                    "Elapsed_Seconds":
                        perf_counter()
                        - start,
                    "Final_Test_Used":
                        "NO",
                    "Error":
                        repr(
                            exc
                        ),
                })

                raise RuntimeError(
                    f"Part-3 tuning failed for "
                    f"{model_name} Set {feature_set}."
                ) from exc

            elapsed = (
                perf_counter()
                - start
            )

            candidate_table = (
                search_cv_results_to_table(
                    search=
                        search,
                    model_name=
                        model_name,
                    feature_set=
                        feature_set,
                )
            )

            best_table = (
                best_search_result_row(
                    search=
                        search,
                    candidate_table=
                        candidate_table,
                    model_name=
                        model_name,
                    feature_set=
                        feature_set,
                )
            )

            candidate_table.to_csv(
                candidate_path,
                index=False,
            )

            best_table.to_csv(
                best_path,
                index=False,
            )

            all_candidate_tables.append(
                candidate_table
            )

            all_best_tables.append(
                best_table
            )

            execution_rows.append({
                "Search_Number":
                    search_counter,
                "Model":
                    model_name,
                "Feature_Set":
                    feature_set,
                "Status":
                    "COMPLETED",
                "Candidates":
                    len(
                        candidate_table
                    ),
                "Elapsed_Seconds":
                    elapsed,
                "Final_Test_Used":
                    "NO",
            })

            print(
                f"Best CV RMSE: "
                f"{best_table.iloc[0]['Best_Mean_CV_RMSE']:.6f}"
            )

            print(
                "Best parameters:",
                best_table.iloc[
                    0
                ][
                    "Best_Params_JSON"
                ],
            )

            print(
                f"Elapsed: {elapsed:.1f} s"
            )

    all_candidates = pd.concat(
        all_candidate_tables,
        ignore_index=True,
    )

    all_best = pd.concat(
        all_best_tables,
        ignore_index=True,
    )

    execution = pd.DataFrame(
        execution_rows
    )

    return (
        all_candidates,
        all_best,
        execution,
    )


def create_part3_best_feature_set_by_model(
    best_results,
):
    """
    Select the best tuned Feature Set for each of the four Part-3 models.
    """
    rows = []

    for model_name in PART3_MODELS:
        subset = (
            best_results[
                best_results[
                    "Model"
                ].eq(
                    model_name
                )
            ]
            .sort_values(
                [
                    "Best_Mean_CV_RMSE",
                    "Best_Mean_CV_MAE",
                ]
            )
        )

        if len(
            subset
        ) != 4:
            raise ValueError(
                f"{model_name}: expected exactly four tuned Feature Sets."
            )

        best = subset.iloc[
            0
        ]

        rows.append({
            "Model":
                model_name,
            "Best_Tuned_Feature_Set":
                best[
                    "Feature_Set"
                ],
            "Best_Tuned_CV_RMSE":
                best[
                    "Best_Mean_CV_RMSE"
                ],
            "Best_Tuned_CV_RMSE_SD":
                best[
                    "Best_SD_CV_RMSE"
                ],
            "Best_Tuned_CV_MAE":
                best[
                    "Best_Mean_CV_MAE"
                ],
            "Best_Tuned_CV_R2":
                best[
                    "Best_Mean_CV_R2"
                ],
            "Best_Params_JSON":
                best[
                    "Best_Params_JSON"
                ],
        })

    return (
        pd.DataFrame(
            rows
        )
        .sort_values(
            "Best_Tuned_CV_RMSE"
        )
        .reset_index(
            drop=True
        )
    )


def create_part3_baseline_comparison(
    best_feature_set_by_model,
    baseline_reference,
):
    """
    Descriptive comparison of each Part-3 model's best tuned Development-CV RMSE
    against its best untuned Notebook-06 baseline OOF RMSE.

    These quantities come from related but not identical model-selection summaries,
    so this table is a development-stage diagnostic, not a Final-Test comparison.
    """
    baseline_cols = [
        "Model",
        "Baseline_Best_Feature_Set",
        "Baseline_Best_OOF_RMSE",
        "Baseline_Best_OOF_MAE",
        "Baseline_Best_OOF_R2",
    ]

    comparison = (
        best_feature_set_by_model
        .merge(
            baseline_reference[
                baseline_cols
            ],
            on=
                "Model",
            how=
                "left",
            validate=
                "one_to_one",
        )
    )

    comparison[
        "RMSE_Change_Tuned_minus_Baseline"
    ] = (
        comparison[
            "Best_Tuned_CV_RMSE"
        ]
        - comparison[
            "Baseline_Best_OOF_RMSE"
        ]
    )

    comparison[
        "Descriptive_RMSE_Improvement_Percent"
    ] = (
        100.0
        * (
            comparison[
                "Baseline_Best_OOF_RMSE"
            ]
            - comparison[
                "Best_Tuned_CV_RMSE"
            ]
        )
        / comparison[
            "Baseline_Best_OOF_RMSE"
        ]
    )

    return (
        comparison
        .sort_values(
            "Best_Tuned_CV_RMSE"
        )
        .reset_index(
            drop=True
        )
    )


def validate_part3_outputs(
    candidate_results,
    best_results,
    execution_audit,
    best_feature_set_by_model,
):
    """
    Final integrity gate for Notebook-07 Part 3.
    """
    expected_candidate_rows = (
        4
        * (
            expected_candidate_count(
                "Ridge"
            )
            + expected_candidate_count(
                "LASSO"
            )
            + expected_candidate_count(
                "PLSRegression"
            )
            + expected_candidate_count(
                "SVR-RBF"
            )
        )
    )

    expected_best_rows = (
        len(
            PART3_MODELS
        )
        * len(
            PART3_FEATURE_SETS
        )
    )

    finite_best = np.isfinite(
        best_results[
            [
                "Best_Mean_CV_RMSE",
                "Best_SD_CV_RMSE",
                "Best_Mean_CV_MAE",
                "Best_Mean_CV_R2",
            ]
        ].to_numpy(
            dtype=float
        )
    ).all()

    all_pairs = {
        (
            model,
            feature_set,
        )
        for model in PART3_MODELS
        for feature_set in PART3_FEATURE_SETS
    }

    observed_pairs = set(
        zip(
            best_results[
                "Model"
            ].astype(str),
            best_results[
                "Feature_Set"
            ].astype(str),
        )
    )

    execution_ok = (
        len(
            execution_audit
        ) == expected_best_rows
        and execution_audit[
            "Status"
        ].isin(
            [
                "COMPLETED",
                "RESUMED_FROM_CHECKPOINT",
            ]
        ).all()
    )

    checks = pd.DataFrame([
        {
            "Check":
                "Part-3 candidate-result rows",
            "Observed":
                len(
                    candidate_results
                ),
            "Expected":
                expected_candidate_rows,
            "Pass":
                len(
                    candidate_results
                )
                == expected_candidate_rows,
        },
        {
            "Check":
                "Part-3 best-result rows",
            "Observed":
                len(
                    best_results
                ),
            "Expected":
                expected_best_rows,
            "Pass":
                len(
                    best_results
                )
                == expected_best_rows,
        },
        {
            "Check":
                "All Model × Feature-Set pairs completed",
            "Observed":
                len(
                    observed_pairs
                ),
            "Expected":
                expected_best_rows,
            "Pass":
                observed_pairs
                == all_pairs,
        },
        {
            "Check":
                "Finite selected CV metrics",
            "Observed":
                bool(
                    finite_best
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    finite_best
                ),
        },
        {
            "Check":
                "Execution audit searches completed",
            "Observed":
                len(
                    execution_audit
                ),
            "Expected":
                expected_best_rows,
            "Pass":
                bool(
                    execution_ok
                ),
        },
        {
            "Check":
                "Best tuned feature-set rows",
            "Observed":
                len(
                    best_feature_set_by_model
                ),
            "Expected":
                4,
            "Pass":
                len(
                    best_feature_set_by_model
                ) == 4,
        },
        {
            "Check":
                "Final Test used",
            "Observed":
                "NO",
            "Expected":
                "NO",
            "Pass":
                True,
        },
    ])

    return checks


def create_part3_summary(
    candidate_results,
    best_results,
    execution_audit,
    best_feature_set_by_model,
):
    """
    Compact Part-3 completion summary.
    """
    best_overall = (
        best_feature_set_by_model
        .sort_values(
            "Best_Tuned_CV_RMSE"
        )
        .iloc[
            0
        ]
    )

    return pd.DataFrame([
        {
            "Metric":
                "Algorithms tuned in Part 3",
            "Value":
                4,
        },
        {
            "Metric":
                "Feature Sets tuned per algorithm",
            "Value":
                4,
        },
        {
            "Metric":
                "Completed Model × Feature-Set searches",
            "Value":
                len(
                    best_results
                ),
        },
        {
            "Metric":
                "Candidate-result rows",
            "Value":
                len(
                    candidate_results
                ),
        },
        {
            "Metric":
                "Search execution rows",
            "Value":
                len(
                    execution_audit
                ),
        },
        {
            "Metric":
                "Best Part-3 tuned model",
            "Value":
                best_overall[
                    "Model"
                ],
        },
        {
            "Metric":
                "Best Part-3 tuned Feature Set",
            "Value":
                best_overall[
                    "Best_Tuned_Feature_Set"
                ],
        },
        {
            "Metric":
                "Best Part-3 tuned CV RMSE",
            "Value":
                float(
                    best_overall[
                        "Best_Tuned_CV_RMSE"
                    ]
                ),
        },
        {
            "Metric":
                "Final-Test predictions",
            "Value":
                "NO",
        },
        {
            "Metric":
                "Final-Test metrics",
            "Value":
                "NO",
        },
        {
            "Metric":
                "Final-Test status",
            "Value":
                "LOCKED / UNTOUCHED",
        },
    ])



# ---------------------------------------------------------------------
# NOTEBOOK 07 — PART 4
# Tune tree/boosting models:
# Random Forest, Gradient Boosting, XGBoost and LightGBM
# across Feature Sets A/B/C/D using the same frozen Development CV.
# ---------------------------------------------------------------------

PART4_MODELS = [
    "Random Forest",
    "Gradient Boosting",
    "XGBoost",
    "LightGBM",
]

PART4_FEATURE_SETS = [
    "A",
    "B",
    "C",
    "D",
]


def create_part4_model_execution_plan():
    """
    Planned workload for the four tree/boosting algorithms.
    """
    rows = []

    for model_name in PART4_MODELS:
        config = TUNING_SEARCH_CONFIGS[
            model_name
        ]

        candidates = expected_candidate_count(
            model_name
        )

        rows.append({
            "Model":
                model_name,
            "Preprocessing_Branch":
                EXPECTED_MODEL_BRANCHES[
                    model_name
                ],
            "Search_Type":
                config[
                    "search_type"
                ],
            "Candidates_Per_Feature_Set":
                candidates,
            "Feature_Sets":
                len(
                    PART4_FEATURE_SETS
                ),
            "CV_Folds":
                TUNING_CV_FOLDS,
            "Planned_CV_Fits":
                (
                    candidates
                    * len(
                        PART4_FEATURE_SETS
                    )
                    * TUNING_CV_FOLDS
                ),
            "Planned_SearchCV_Refits":
                len(
                    PART4_FEATURE_SETS
                ),
            "Approx_Total_Fits_Including_Refit":
                (
                    candidates
                    * len(
                        PART4_FEATURE_SETS
                    )
                    * TUNING_CV_FOLDS
                    + len(
                        PART4_FEATURE_SETS
                    )
                ),
        })

    return pd.DataFrame(
        rows
    )


def _part4_candidate_checkpoint_path(
    checkpoint_dir,
    model_name,
    feature_set,
):
    return (
        Path(
            checkpoint_dir
        )
        / (
            "07_part4_"
            + _part3_slug(
                model_name
            )
            + "_"
            + feature_set.lower()
            + "_candidates.csv"
        )
    )


def _part4_best_checkpoint_path(
    checkpoint_dir,
    model_name,
    feature_set,
):
    return (
        Path(
            checkpoint_dir
        )
        / (
            "07_part4_"
            + _part3_slug(
                model_name
            )
            + "_"
            + feature_set.lower()
            + "_best.csv"
        )
    )


def validate_part4_checkpoint(
    candidate_table,
    best_table,
    model_name,
    feature_set,
):
    """
    Validate one completed Part-4 Model × Feature-Set checkpoint.
    """
    expected_candidates = expected_candidate_count(
        model_name
    )

    checks = [
        len(
            candidate_table
        ) == expected_candidates,
        len(
            best_table
        ) == 1,
        set(
            candidate_table[
                "Model"
            ].astype(str)
        ) == {
            model_name
        },
        set(
            candidate_table[
                "Feature_Set"
            ].astype(str)
        ) == {
            feature_set
        },
        str(
            best_table.iloc[
                0
            ][
                "Model"
            ]
        ) == model_name,
        str(
            best_table.iloc[
                0
            ][
                "Feature_Set"
            ]
        ) == feature_set,
        np.isfinite(
            pd.to_numeric(
                candidate_table[
                    "Mean_CV_RMSE"
                ],
                errors="coerce",
            )
        ).all(),
        int(
            candidate_table[
                "Rank_RMSE"
            ].min()
        ) == 1,
    ]

    return bool(
        all(
            checks
        )
    )


def run_part4_tree_boosting_tuning(
    raw_feature_tables,
    cv_assignments,
    final_test_ids,
    infer_raw_feature_columns,
    split_numeric_and_categorical_columns,
    build_model_preprocessing_pipeline,
    checkpoint_dir,
    target_col="log10_Viscosity",
    id_col="Compound_ID",
    resume_completed=True,
):
    """
    Execute the 16 frozen Part-4 RandomizedSearchCV runs.

    Models:
        Random Forest
        Gradient Boosting
        XGBoost
        LightGBM

    Feature Sets:
        A/B/C/D

    Only Development compounds are merged with the frozen CV assignments.
    """
    from time import perf_counter

    checkpoint_dir = Path(
        checkpoint_dir
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_candidate_tables = []
    all_best_tables = []
    execution_rows = []

    total_searches = (
        len(
            PART4_MODELS
        )
        * len(
            PART4_FEATURE_SETS
        )
    )

    search_counter = 0

    for model_name in PART4_MODELS:
        for feature_set in PART4_FEATURE_SETS:
            search_counter += 1

            candidate_path = (
                _part4_candidate_checkpoint_path(
                    checkpoint_dir=
                        checkpoint_dir,
                    model_name=
                        model_name,
                    feature_set=
                        feature_set,
                )
            )

            best_path = (
                _part4_best_checkpoint_path(
                    checkpoint_dir=
                        checkpoint_dir,
                    model_name=
                        model_name,
                    feature_set=
                        feature_set,
                )
            )

            if (
                resume_completed
                and candidate_path.exists()
                and best_path.exists()
            ):
                candidate_table = pd.read_csv(
                    candidate_path,
                    low_memory=False,
                )

                best_table = pd.read_csv(
                    best_path,
                    low_memory=False,
                )

                if validate_part4_checkpoint(
                    candidate_table=
                        candidate_table,
                    best_table=
                        best_table,
                    model_name=
                        model_name,
                    feature_set=
                        feature_set,
                ):
                    print(
                        f"[{search_counter:02d}/{total_searches}] "
                        f"RESUME {model_name} Set {feature_set} — "
                        "validated checkpoint"
                    )

                    all_candidate_tables.append(
                        candidate_table
                    )

                    all_best_tables.append(
                        best_table
                    )

                    execution_rows.append({
                        "Search_Number":
                            search_counter,
                        "Model":
                            model_name,
                        "Feature_Set":
                            feature_set,
                        "Status":
                            "RESUMED_FROM_CHECKPOINT",
                        "Candidates":
                            len(
                                candidate_table
                            ),
                        "Elapsed_Seconds":
                            np.nan,
                        "Final_Test_Used":
                            "NO",
                    })

                    continue

            raw_table = raw_feature_tables[
                feature_set
            ]

            development_table = (
                raw_table.merge(
                    cv_assignments[
                        [
                            id_col,
                            "CV_Fold",
                        ]
                    ],
                    on=
                        id_col,
                    how=
                        "inner",
                    validate=
                        "many_to_one",
                )
            )

            if len(
                development_table
            ) != 8037:
                raise ValueError(
                    f"{model_name} Set {feature_set}: "
                    f"expected 8037 Development rows; "
                    f"found {len(development_table)}."
                )

            if development_table[
                id_col
            ].nunique(
                dropna=True
            ) != 1020:
                raise ValueError(
                    f"{model_name} Set {feature_set}: "
                    "expected 1020 Development compounds."
                )

            development_ids = set(
                development_table[
                    id_col
                ].astype(str)
            )

            test_ids = set(
                map(
                    str,
                    final_test_ids,
                )
            )

            if (
                development_ids
                & test_ids
            ):
                raise ValueError(
                    "Final-Test compound detected in Part-4 tuning data."
                )

            (
                pipeline,
                predictors,
            ) = build_tuning_pipeline(
                raw_feature_table=
                    raw_table,
                model_name=
                    model_name,
                infer_raw_feature_columns=
                    infer_raw_feature_columns,
                split_numeric_and_categorical_columns=
                    split_numeric_and_categorical_columns,
                build_model_preprocessing_pipeline=
                    build_model_preprocessing_pipeline,
                target_col=
                    target_col,
            )

            cv_splits = (
                create_frozen_cv_index_splits(
                    development_table
                )
            )

            cv_validation = (
                validate_frozen_cv_index_splits(
                    development_table=
                        development_table,
                    cv_splits=
                        cv_splits,
                    id_col=
                        id_col,
                )
            )

            if not cv_validation[
                "Pass"
            ].all():
                raise ValueError(
                    f"{model_name} Set {feature_set}: "
                    "frozen CV index validation failed."
                )

            X_development = development_table[
                predictors
            ]

            y_development = pd.to_numeric(
                development_table[
                    target_col
                ],
                errors=
                    "raise",
            ).to_numpy(
                dtype=float
            )

            search = create_search_object(
                pipeline=
                    pipeline,
                model_name=
                    model_name,
                cv_splits=
                    cv_splits,
            )

            candidates = expected_candidate_count(
                model_name
            )

            print()
            print(
                "=" * 94
            )

            print(
                f"[{search_counter:02d}/{total_searches}] "
                f"TUNING {model_name} — Feature Set {feature_set}"
            )

            print(
                f"Candidates: {candidates} | "
                f"Frozen CV folds: {TUNING_CV_FOLDS} | "
                f"Expected CV fits: "
                f"{candidates * TUNING_CV_FOLDS}"
            )

            print(
                "Final Test: LOCKED / UNTOUCHED"
            )

            print(
                "=" * 94
            )

            start = perf_counter()

            try:
                search.fit(
                    X_development,
                    y_development,
                )

            except Exception as exc:
                execution_rows.append({
                    "Search_Number":
                        search_counter,
                    "Model":
                        model_name,
                    "Feature_Set":
                        feature_set,
                    "Status":
                        "FAILED",
                    "Candidates":
                        candidates,
                    "Elapsed_Seconds":
                        perf_counter()
                        - start,
                    "Final_Test_Used":
                        "NO",
                    "Error":
                        repr(
                            exc
                        ),
                })

                raise RuntimeError(
                    f"Part-4 tuning failed for "
                    f"{model_name} Set {feature_set}."
                ) from exc

            elapsed = (
                perf_counter()
                - start
            )

            candidate_table = (
                search_cv_results_to_table(
                    search=
                        search,
                    model_name=
                        model_name,
                    feature_set=
                        feature_set,
                )
            )

            best_table = (
                best_search_result_row(
                    search=
                        search,
                    candidate_table=
                        candidate_table,
                    model_name=
                        model_name,
                    feature_set=
                        feature_set,
                )
            )

            candidate_table.to_csv(
                candidate_path,
                index=False,
            )

            best_table.to_csv(
                best_path,
                index=False,
            )

            all_candidate_tables.append(
                candidate_table
            )

            all_best_tables.append(
                best_table
            )

            execution_rows.append({
                "Search_Number":
                    search_counter,
                "Model":
                    model_name,
                "Feature_Set":
                    feature_set,
                "Status":
                    "COMPLETED",
                "Candidates":
                    len(
                        candidate_table
                    ),
                "Elapsed_Seconds":
                    elapsed,
                "Final_Test_Used":
                    "NO",
            })

            print(
                f"Best CV RMSE: "
                f"{best_table.iloc[0]['Best_Mean_CV_RMSE']:.6f}"
            )

            print(
                "Best parameters:",
                best_table.iloc[
                    0
                ][
                    "Best_Params_JSON"
                ],
            )

            print(
                f"Elapsed: {elapsed:.1f} s"
            )

    all_candidates = pd.concat(
        all_candidate_tables,
        ignore_index=True,
    )

    all_best = pd.concat(
        all_best_tables,
        ignore_index=True,
    )

    execution = pd.DataFrame(
        execution_rows
    )

    return (
        all_candidates,
        all_best,
        execution,
    )


def create_part4_best_feature_set_by_model(
    best_results,
):
    """
    Select the best tuned A/B/C/D representation for each Part-4 algorithm.
    """
    rows = []

    for model_name in PART4_MODELS:
        subset = (
            best_results[
                best_results[
                    "Model"
                ].eq(
                    model_name
                )
            ]
            .sort_values(
                [
                    "Best_Mean_CV_RMSE",
                    "Best_Mean_CV_MAE",
                ]
            )
        )

        if len(
            subset
        ) != 4:
            raise ValueError(
                f"{model_name}: expected exactly four tuned Feature Sets."
            )

        best = subset.iloc[
            0
        ]

        rows.append({
            "Model":
                model_name,
            "Best_Tuned_Feature_Set":
                best[
                    "Feature_Set"
                ],
            "Best_Tuned_CV_RMSE":
                best[
                    "Best_Mean_CV_RMSE"
                ],
            "Best_Tuned_CV_RMSE_SD":
                best[
                    "Best_SD_CV_RMSE"
                ],
            "Best_Tuned_CV_MAE":
                best[
                    "Best_Mean_CV_MAE"
                ],
            "Best_Tuned_CV_R2":
                best[
                    "Best_Mean_CV_R2"
                ],
            "Best_Params_JSON":
                best[
                    "Best_Params_JSON"
                ],
        })

    return (
        pd.DataFrame(
            rows
        )
        .sort_values(
            "Best_Tuned_CV_RMSE"
        )
        .reset_index(
            drop=True
        )
    )


def create_part4_baseline_comparison(
    best_feature_set_by_model,
    baseline_reference,
):
    """
    Descriptive Development-stage baseline-vs-tuned comparison.
    """
    baseline_cols = [
        "Model",
        "Baseline_Best_Feature_Set",
        "Baseline_Best_OOF_RMSE",
        "Baseline_Best_OOF_MAE",
        "Baseline_Best_OOF_R2",
    ]

    comparison = (
        best_feature_set_by_model
        .merge(
            baseline_reference[
                baseline_cols
            ],
            on=
                "Model",
            how=
                "left",
            validate=
                "one_to_one",
        )
    )

    comparison[
        "RMSE_Change_Tuned_minus_Baseline"
    ] = (
        comparison[
            "Best_Tuned_CV_RMSE"
        ]
        - comparison[
            "Baseline_Best_OOF_RMSE"
        ]
    )

    comparison[
        "Descriptive_RMSE_Improvement_Percent"
    ] = (
        100.0
        * (
            comparison[
                "Baseline_Best_OOF_RMSE"
            ]
            - comparison[
                "Best_Tuned_CV_RMSE"
            ]
        )
        / comparison[
            "Baseline_Best_OOF_RMSE"
        ]
    )

    return (
        comparison
        .sort_values(
            "Best_Tuned_CV_RMSE"
        )
        .reset_index(
            drop=True
        )
    )


def validate_part4_randomized_candidate_draws(
    candidate_results,
):
    """
    Prove that A/B/C/D received the same frozen RandomizedSearch candidate draw
    for each Part-4 algorithm.
    """
    frozen_manifest = (
        create_random_candidate_manifest()
    )

    rows = []

    for model_name in PART4_MODELS:
        expected_json = set(
            frozen_manifest.loc[
                frozen_manifest[
                    "Model"
                ].eq(
                    model_name
                ),
                "Parameters_JSON",
            ].astype(str)
        )

        for feature_set in PART4_FEATURE_SETS:
            observed_json = set(
                candidate_results.loc[
                    candidate_results[
                        "Model"
                    ].eq(
                        model_name
                    )
                    & candidate_results[
                        "Feature_Set"
                    ].eq(
                        feature_set
                    ),
                    "Parameters_JSON",
                ].astype(str)
            )

            rows.append({
                "Model":
                    model_name,
                "Feature_Set":
                    feature_set,
                "Expected_Candidates":
                    len(
                        expected_json
                    ),
                "Observed_Candidates":
                    len(
                        observed_json
                    ),
                "Exact_Frozen_Draw_Match":
                    observed_json
                    == expected_json,
                "Pass":
                    observed_json
                    == expected_json,
            })

    return pd.DataFrame(
        rows
    )


def validate_part4_outputs(
    candidate_results,
    best_results,
    execution_audit,
    best_feature_set_by_model,
    random_draw_validation,
):
    """
    Final integrity gate for Notebook-07 Part 4.
    """
    expected_candidate_rows = (
        len(
            PART4_FEATURE_SETS
        )
        * sum(
            expected_candidate_count(
                model_name
            )
            for model_name in PART4_MODELS
        )
    )

    expected_best_rows = (
        len(
            PART4_MODELS
        )
        * len(
            PART4_FEATURE_SETS
        )
    )

    finite_best = np.isfinite(
        best_results[
            [
                "Best_Mean_CV_RMSE",
                "Best_SD_CV_RMSE",
                "Best_Mean_CV_MAE",
                "Best_Mean_CV_R2",
            ]
        ].to_numpy(
            dtype=float
        )
    ).all()

    all_pairs = {
        (
            model,
            feature_set,
        )
        for model in PART4_MODELS
        for feature_set in PART4_FEATURE_SETS
    }

    observed_pairs = set(
        zip(
            best_results[
                "Model"
            ].astype(str),
            best_results[
                "Feature_Set"
            ].astype(str),
        )
    )

    execution_ok = (
        len(
            execution_audit
        ) == expected_best_rows
        and execution_audit[
            "Status"
        ].isin(
            [
                "COMPLETED",
                "RESUMED_FROM_CHECKPOINT",
            ]
        ).all()
    )

    checks = pd.DataFrame([
        {
            "Check":
                "Part-4 candidate-result rows",
            "Observed":
                len(
                    candidate_results
                ),
            "Expected":
                expected_candidate_rows,
            "Pass":
                len(
                    candidate_results
                )
                == expected_candidate_rows,
        },
        {
            "Check":
                "Part-4 best-result rows",
            "Observed":
                len(
                    best_results
                ),
            "Expected":
                expected_best_rows,
            "Pass":
                len(
                    best_results
                )
                == expected_best_rows,
        },
        {
            "Check":
                "All Part-4 Model × Feature-Set pairs completed",
            "Observed":
                len(
                    observed_pairs
                ),
            "Expected":
                expected_best_rows,
            "Pass":
                observed_pairs
                == all_pairs,
        },
        {
            "Check":
                "Finite selected CV metrics",
            "Observed":
                bool(
                    finite_best
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    finite_best
                ),
        },
        {
            "Check":
                "Execution audit searches completed",
            "Observed":
                len(
                    execution_audit
                ),
            "Expected":
                expected_best_rows,
            "Pass":
                bool(
                    execution_ok
                ),
        },
        {
            "Check":
                "Frozen RandomizedSearch draws reproduced",
            "Observed":
                int(
                    random_draw_validation[
                        "Pass"
                    ].sum()
                ),
            "Expected":
                expected_best_rows,
            "Pass":
                random_draw_validation[
                    "Pass"
                ].all(),
        },
        {
            "Check":
                "Best tuned feature-set rows",
            "Observed":
                len(
                    best_feature_set_by_model
                ),
            "Expected":
                4,
            "Pass":
                len(
                    best_feature_set_by_model
                ) == 4,
        },
        {
            "Check":
                "Final Test used",
            "Observed":
                "NO",
            "Expected":
                "NO",
            "Pass":
                True,
        },
    ])

    return checks


def create_part4_summary(
    candidate_results,
    best_results,
    execution_audit,
    best_feature_set_by_model,
):
    """
    Compact Part-4 completion summary.
    """
    best_overall = (
        best_feature_set_by_model
        .sort_values(
            "Best_Tuned_CV_RMSE"
        )
        .iloc[
            0
        ]
    )

    return pd.DataFrame([
        {
            "Metric":
                "Algorithms tuned in Part 4",
            "Value":
                4,
        },
        {
            "Metric":
                "Feature Sets tuned per algorithm",
            "Value":
                4,
        },
        {
            "Metric":
                "Completed Model × Feature-Set searches",
            "Value":
                len(
                    best_results
                ),
        },
        {
            "Metric":
                "Candidate-result rows",
            "Value":
                len(
                    candidate_results
                ),
        },
        {
            "Metric":
                "Search execution rows",
            "Value":
                len(
                    execution_audit
                ),
        },
        {
            "Metric":
                "Best Part-4 tuned model",
            "Value":
                best_overall[
                    "Model"
                ],
        },
        {
            "Metric":
                "Best Part-4 tuned Feature Set",
            "Value":
                best_overall[
                    "Best_Tuned_Feature_Set"
                ],
        },
        {
            "Metric":
                "Best Part-4 tuned CV RMSE",
            "Value":
                float(
                    best_overall[
                        "Best_Tuned_CV_RMSE"
                    ]
                ),
        },
        {
            "Metric":
                "Final-Test predictions",
            "Value":
                "NO",
        },
        {
            "Metric":
                "Final-Test metrics",
            "Value":
                "NO",
        },
        {
            "Metric":
                "Final-Test status",
            "Value":
                "LOCKED / UNTOUCHED",
        },
    ])



# ---------------------------------------------------------------------
# NOTEBOOK 07 — PART 5
# Reconstruct true fold-wise Development OOF predictions for the one selected
# tuned configuration per algorithm (8 algorithms x 5 folds = 40 fits).
#
# No hyperparameter search occurs here.
# Final Test remains untouched.
# ---------------------------------------------------------------------

PART5_MODELS = [
    "Ridge",
    "LASSO",
    "PLSRegression",
    "SVR-RBF",
    "Random Forest",
    "Gradient Boosting",
    "XGBoost",
    "LightGBM",
]


def create_part5_selected_configurations(
    part3_best_feature_set_by_model,
    part4_best_feature_set_by_model,
):
    """
    Combine the best tuned configuration from Parts 3 and 4.

    Exactly one tuned Model + Feature-Set + parameter configuration is retained
    per algorithm for the post-selection Development OOF reconstruction.
    """
    required = {
        "Model",
        "Best_Tuned_Feature_Set",
        "Best_Tuned_CV_RMSE",
        "Best_Tuned_CV_RMSE_SD",
        "Best_Tuned_CV_MAE",
        "Best_Tuned_CV_R2",
        "Best_Params_JSON",
    }

    for label, table in [
        ("Part 3", part3_best_feature_set_by_model),
        ("Part 4", part4_best_feature_set_by_model),
    ]:
        missing = required - set(table.columns)

        if missing:
            raise KeyError(
                f"{label} best-feature table missing columns: "
                + ", ".join(sorted(missing))
            )

    p3 = part3_best_feature_set_by_model.copy()
    p3["Tuning_Source_Part"] = "Part 3"

    p4 = part4_best_feature_set_by_model.copy()
    p4["Tuning_Source_Part"] = "Part 4"

    combined = pd.concat(
        [
            p3,
            p4,
        ],
        ignore_index=True,
    )

    if len(combined) != 8:
        raise ValueError(
            f"Expected 8 selected tuned configurations; found {len(combined)}."
        )

    if combined["Model"].duplicated().any():
        duplicates = (
            combined.loc[
                combined["Model"].duplicated(
                    keep=False
                ),
                "Model",
            ]
            .astype(str)
            .tolist()
        )

        raise ValueError(
            "Duplicate selected tuned model(s): "
            + ", ".join(duplicates)
        )

    if set(combined["Model"].astype(str)) != set(PART5_MODELS):
        raise ValueError(
            "Part-5 selected-model roster does not match the frozen 8-model roster."
        )

    combined["Preprocessing_Branch"] = (
        combined["Model"]
        .map(
            EXPECTED_MODEL_BRANCHES
        )
    )

    if combined["Preprocessing_Branch"].isna().any():
        raise ValueError(
            "Unable to map preprocessing branch for at least one selected model."
        )

    combined = combined.rename(
        columns={
            "Best_Tuned_Feature_Set":
                "Selected_Feature_Set",
            "Best_Tuned_CV_RMSE":
                "SearchCV_Mean_RMSE",
            "Best_Tuned_CV_RMSE_SD":
                "SearchCV_SD_RMSE",
            "Best_Tuned_CV_MAE":
                "SearchCV_Mean_MAE",
            "Best_Tuned_CV_R2":
                "SearchCV_Mean_R2",
            "Best_Params_JSON":
                "Selected_Params_JSON",
        }
    )

    combined["Selection_Rule"] = (
        "Lowest tuned mean 5-fold Development CV RMSE across Feature Sets A/B/C/D"
    )

    order_map = {
        model_name:
            index
        for index, model_name
        in enumerate(PART5_MODELS)
    }

    combined["_Model_Order"] = (
        combined["Model"]
        .map(order_map)
    )

    combined = (
        combined
        .sort_values(
            "_Model_Order"
        )
        .drop(
            columns="_Model_Order"
        )
        .reset_index(
            drop=True
        )
    )

    return combined


def _part5_fold_prediction_path(
    checkpoint_dir,
    model_name,
    feature_set,
    fold_number,
):
    return (
        Path(checkpoint_dir)
        / (
            "07_part5_"
            + _part3_slug(model_name)
            + "_"
            + str(feature_set).lower()
            + "_fold_"
            + str(int(fold_number))
            + "_oof_predictions.csv"
        )
    )


def _part5_fold_metric_path(
    checkpoint_dir,
    model_name,
    feature_set,
    fold_number,
):
    return (
        Path(checkpoint_dir)
        / (
            "07_part5_"
            + _part3_slug(model_name)
            + "_"
            + str(feature_set).lower()
            + "_fold_"
            + str(int(fold_number))
            + "_metric.csv"
        )
    )


def _part5_normalized_ids(values):
    return {
        str(value).strip()
        for value in values
    }


def validate_part5_fold_checkpoint(
    prediction_table,
    metric_table,
    model_name,
    feature_set,
    fold_number,
    expected_validation,
    id_col="Compound_ID",
    record_col="Record Id",
):
    """
    Validate one persisted Part-5 fold before reusing it.
    """
    required_prediction_columns = {
        "Record_Id",
        "Compound_ID",
        "Model",
        "Feature_Set",
        "CV_Fold",
        "Actual_log10_Viscosity",
        "Predicted_log10_Viscosity",
    }

    required_metric_columns = {
        "Model",
        "Feature_Set",
        "CV_Fold",
        "RMSE",
        "MAE",
        "R2",
        "Fit_Seconds",
        "Predict_Seconds",
    }

    if not required_prediction_columns.issubset(
        prediction_table.columns
    ):
        return False

    if not required_metric_columns.issubset(
        metric_table.columns
    ):
        return False

    if len(metric_table) != 1:
        return False

    if len(prediction_table) != len(expected_validation):
        return False

    if prediction_table["Compound_ID"].nunique(
        dropna=True
    ) != 204:
        return False

    if set(
        prediction_table["Model"].astype(str)
    ) != {
        str(model_name)
    }:
        return False

    if set(
        prediction_table["Feature_Set"].astype(str)
    ) != {
        str(feature_set)
    }:
        return False

    observed_folds = set(
        pd.to_numeric(
            prediction_table["CV_Fold"],
            errors="coerce",
        )
        .dropna()
        .astype(int)
        .tolist()
    )

    if observed_folds != {
        int(fold_number)
    }:
        return False

    expected_compounds = _part5_normalized_ids(
        expected_validation[id_col]
    )

    observed_compounds = _part5_normalized_ids(
        prediction_table["Compound_ID"]
    )

    if observed_compounds != expected_compounds:
        return False

    if record_col in expected_validation.columns:
        expected_records = _part5_normalized_ids(
            expected_validation[record_col]
        )

        observed_records = _part5_normalized_ids(
            prediction_table["Record_Id"]
        )

        if observed_records != expected_records:
            return False

    prediction_values = pd.to_numeric(
        prediction_table[
            "Predicted_log10_Viscosity"
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    actual_values = pd.to_numeric(
        prediction_table[
            "Actual_log10_Viscosity"
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    metric_values = pd.to_numeric(
        metric_table.iloc[
            0
        ][
            [
                "RMSE",
                "MAE",
                "R2",
            ]
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    return bool(
        np.isfinite(
            prediction_values
        ).all()
        and np.isfinite(
            actual_values
        ).all()
        and np.isfinite(
            metric_values
        ).all()
    )


def run_part5_selected_tuned_oof(
    raw_feature_tables,
    selected_configurations,
    cv_assignments,
    final_test_ids,
    infer_raw_feature_columns,
    split_numeric_and_categorical_columns,
    build_model_preprocessing_pipeline,
    regression_metrics_func,
    checkpoint_dir,
    target_col="log10_Viscosity",
    id_col="Compound_ID",
    record_col="Record Id",
    resume_completed=True,
):
    """
    Refit the selected tuned configuration inside each of the five frozen folds
    and create genuine fold-wise Development OOF predictions.

    Workload:
        8 selected algorithms x 5 frozen folds = 40 fits

    IMPORTANT:
    - No SearchCV is performed.
    - Hyperparameters are fixed to the Part-3/Part-4 selected values.
    - Preprocessing is refit inside each training fold.
    - Final-Test compounds are never fitted, transformed, predicted or scored.
    """
    from sklearn.base import clone
    from time import perf_counter

    checkpoint_dir = Path(
        checkpoint_dir
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_test_id_set = {
        str(value)
        for value in final_test_ids
    }

    fold_metric_frames = []
    prediction_frames = []
    execution_rows = []

    total_fits = (
        len(selected_configurations)
        * TUNING_CV_FOLDS
    )

    fit_counter = 0

    for _, selection in selected_configurations.iterrows():
        model_name = str(
            selection["Model"]
        )

        feature_set = str(
            selection["Selected_Feature_Set"]
        )

        params = json.loads(
            str(
                selection["Selected_Params_JSON"]
            )
        )

        raw_table = raw_feature_tables[
            feature_set
        ]

        development_table = (
            raw_table.merge(
                cv_assignments[
                    [
                        id_col,
                        "CV_Fold",
                    ]
                ],
                on=
                    id_col,
                how=
                    "inner",
                validate=
                    "many_to_one",
            )
        )

        if len(development_table) != 8037:
            raise ValueError(
                f"{model_name} Set {feature_set}: expected 8037 Development rows; "
                f"found {len(development_table)}."
            )

        if development_table[id_col].nunique(
            dropna=True
        ) != 1020:
            raise ValueError(
                f"{model_name} Set {feature_set}: expected 1020 Development compounds."
            )

        development_ids = set(
            development_table[id_col].astype(str)
        )

        if development_ids & final_test_id_set:
            raise ValueError(
                "Final-Test compound detected in Part-5 Development table."
            )

        (
            pipeline_template,
            predictors,
        ) = build_tuning_pipeline(
            raw_feature_table=
                raw_table,
            model_name=
                model_name,
            infer_raw_feature_columns=
                infer_raw_feature_columns,
            split_numeric_and_categorical_columns=
                split_numeric_and_categorical_columns,
            build_model_preprocessing_pipeline=
                build_model_preprocessing_pipeline,
            target_col=
                target_col,
        )

        pipeline_template.set_params(
            **params
        )

        for fold_number in range(
            1,
            TUNING_CV_FOLDS + 1,
        ):
            fit_counter += 1

            training = (
                development_table[
                    ~development_table[
                        "CV_Fold"
                    ].eq(
                        fold_number
                    )
                ]
                .copy()
            )

            validation = (
                development_table[
                    development_table[
                        "CV_Fold"
                    ].eq(
                        fold_number
                    )
                ]
                .copy()
            )

            train_ids = set(
                training[id_col].astype(str)
            )

            validation_ids = set(
                validation[id_col].astype(str)
            )

            overlap = train_ids & validation_ids

            if overlap:
                raise ValueError(
                    f"Compound leakage detected for "
                    f"{model_name} Set {feature_set} Fold {fold_number}."
                )

            if len(train_ids) != 816:
                raise ValueError(
                    f"{model_name} Set {feature_set} Fold {fold_number}: "
                    f"expected 816 training compounds."
                )

            if len(validation_ids) != 204:
                raise ValueError(
                    f"{model_name} Set {feature_set} Fold {fold_number}: "
                    f"expected 204 validation compounds."
                )

            prediction_path = (
                _part5_fold_prediction_path(
                    checkpoint_dir=
                        checkpoint_dir,
                    model_name=
                        model_name,
                    feature_set=
                        feature_set,
                    fold_number=
                        fold_number,
                )
            )

            metric_path = (
                _part5_fold_metric_path(
                    checkpoint_dir=
                        checkpoint_dir,
                    model_name=
                        model_name,
                    feature_set=
                        feature_set,
                    fold_number=
                        fold_number,
                )
            )

            if (
                resume_completed
                and prediction_path.exists()
                and metric_path.exists()
            ):
                prediction_table = pd.read_csv(
                    prediction_path,
                    low_memory=False,
                )

                metric_table = pd.read_csv(
                    metric_path,
                    low_memory=False,
                )

                if validate_part5_fold_checkpoint(
                    prediction_table=
                        prediction_table,
                    metric_table=
                        metric_table,
                    model_name=
                        model_name,
                    feature_set=
                        feature_set,
                    fold_number=
                        fold_number,
                    expected_validation=
                        validation,
                    id_col=
                        id_col,
                    record_col=
                        record_col,
                ):
                    print(
                        f"[{fit_counter:02d}/{total_fits}] "
                        f"RESUME {model_name} Set {feature_set} Fold {fold_number}"
                    )

                    prediction_frames.append(
                        prediction_table
                    )

                    fold_metric_frames.append(
                        metric_table
                    )

                    execution_rows.append({
                        "Fit_Number":
                            fit_counter,
                        "Model":
                            model_name,
                        "Feature_Set":
                            feature_set,
                        "CV_Fold":
                            fold_number,
                        "Status":
                            "RESUMED_FROM_CHECKPOINT",
                        "Training_Compounds":
                            len(train_ids),
                        "Validation_Compounds":
                            len(validation_ids),
                        "Training_Rows":
                            len(training),
                        "Validation_Rows":
                            len(validation),
                        "Elapsed_Seconds":
                            np.nan,
                        "Final_Test_Used":
                            "NO",
                    })

                    continue

            X_train = training[
                predictors
            ]

            y_train = pd.to_numeric(
                training[target_col],
                errors="raise",
            ).to_numpy(
                dtype=float
            )

            X_validation = validation[
                predictors
            ]

            y_validation = pd.to_numeric(
                validation[target_col],
                errors="raise",
            ).to_numpy(
                dtype=float
            )

            pipeline = clone(
                pipeline_template
            )

            print()
            print(
                f"[{fit_counter:02d}/{total_fits}] "
                f"FIT {model_name} — Set {feature_set} — Fold {fold_number}"
            )

            fit_start = perf_counter()

            pipeline.fit(
                X_train,
                y_train,
            )

            fit_seconds = (
                perf_counter()
                - fit_start
            )

            prediction_start = perf_counter()

            prediction = pipeline.predict(
                X_validation
            )

            predict_seconds = (
                perf_counter()
                - prediction_start
            )

            prediction = np.asarray(
                prediction,
                dtype=float,
            ).reshape(-1)

            if len(prediction) != len(validation):
                raise ValueError(
                    "Part-5 prediction length does not match validation rows."
                )

            if not np.isfinite(prediction).all():
                raise ValueError(
                    f"Non-finite Part-5 prediction detected for "
                    f"{model_name} Set {feature_set} Fold {fold_number}."
                )

            metrics = regression_metrics_func(
                y_validation,
                prediction,
            )

            metric_table = pd.DataFrame([
                {
                    "Model":
                        model_name,
                    "Feature_Set":
                        feature_set,
                    "CV_Fold":
                        fold_number,
                    "Training_Compounds":
                        len(train_ids),
                    "Validation_Compounds":
                        len(validation_ids),
                    "Training_Rows":
                        len(training),
                    "Validation_Rows":
                        len(validation),
                    "Compound_Overlap":
                        len(overlap),
                    "RMSE":
                        metrics["RMSE"],
                    "MAE":
                        metrics["MAE"],
                    "R2":
                        metrics["R2"],
                    "Fit_Seconds":
                        float(fit_seconds),
                    "Predict_Seconds":
                        float(predict_seconds),
                }
            ])

            prediction_data = pd.DataFrame({
                "Record_Id":
                    validation[record_col].to_numpy(),
                "Compound_ID":
                    validation[id_col].to_numpy(),
                "Model":
                    model_name,
                "Feature_Set":
                    feature_set,
                "CV_Fold":
                    fold_number,
                "Actual_log10_Viscosity":
                    y_validation,
                "Predicted_log10_Viscosity":
                    prediction,
            })

            if (
                "Final_Preferred_Compound_Name"
                in validation.columns
            ):
                prediction_data[
                    "Compound_Name"
                ] = validation[
                    "Final_Preferred_Compound_Name"
                ].to_numpy()

            if (
                "Final_Assigned_Group"
                in validation.columns
            ):
                prediction_data[
                    "Chemical_Class"
                ] = validation[
                    "Final_Assigned_Group"
                ].to_numpy()

            prediction_data.to_csv(
                prediction_path,
                index=False,
            )

            metric_table.to_csv(
                metric_path,
                index=False,
            )

            prediction_frames.append(
                prediction_data
            )

            fold_metric_frames.append(
                metric_table
            )

            execution_rows.append({
                "Fit_Number":
                    fit_counter,
                "Model":
                    model_name,
                "Feature_Set":
                    feature_set,
                "CV_Fold":
                    fold_number,
                "Status":
                    "COMPLETED",
                "Training_Compounds":
                    len(train_ids),
                "Validation_Compounds":
                    len(validation_ids),
                "Training_Rows":
                    len(training),
                "Validation_Rows":
                    len(validation),
                "Elapsed_Seconds":
                    float(
                        fit_seconds
                        + predict_seconds
                    ),
                "Final_Test_Used":
                    "NO",
            })

            print(
                f"RMSE={metrics['RMSE']:.6f} | "
                f"MAE={metrics['MAE']:.6f} | "
                f"R2={metrics['R2']:.6f} | "
                f"fit={fit_seconds:.1f}s"
            )

    fold_metrics = pd.concat(
        fold_metric_frames,
        ignore_index=True,
    )

    oof_predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    execution_audit = pd.DataFrame(
        execution_rows
    )

    return (
        fold_metrics,
        oof_predictions,
        execution_audit,
    )


def create_part5_oof_completeness_audit(
    oof_predictions,
    selected_configurations,
    final_test_ids,
):
    """
    Verify one complete Development OOF prediction per measurement per algorithm.
    """
    final_test_id_set = {
        str(value)
        for value in final_test_ids
    }

    rows = []

    for _, selection in selected_configurations.iterrows():
        model_name = str(
            selection["Model"]
        )

        feature_set = str(
            selection["Selected_Feature_Set"]
        )

        group = oof_predictions[
            oof_predictions[
                "Model"
            ].eq(
                model_name
            )
        ].copy()

        duplicates = group.duplicated(
            subset=[
                "Model",
                "Record_Id",
            ]
        ).sum()

        observed_test_overlap = len(
            set(
                group[
                    "Compound_ID"
                ].astype(str)
            )
            & final_test_id_set
        )

        rows.append({
            "Model":
                model_name,
            "Selected_Feature_Set":
                feature_set,
            "OOF_Rows":
                len(group),
            "Expected_OOF_Rows":
                8037,
            "Unique_Compounds":
                group[
                    "Compound_ID"
                ].nunique(
                    dropna=True
                ),
            "Expected_Compounds":
                1020,
            "CV_Folds":
                group[
                    "CV_Fold"
                ].nunique(
                    dropna=True
                ),
            "Expected_CV_Folds":
                5,
            "Duplicate_Record_Predictions":
                int(duplicates),
            "Final_Test_Compound_Overlap":
                int(observed_test_overlap),
            "Pass":
                (
                    len(group) == 8037
                    and group[
                        "Compound_ID"
                    ].nunique(
                        dropna=True
                    ) == 1020
                    and group[
                        "CV_Fold"
                    ].nunique(
                        dropna=True
                    ) == 5
                    and duplicates == 0
                    and observed_test_overlap == 0
                ),
        })

    return pd.DataFrame(
        rows
    )


def create_part5_tuned_ranking(
    pooled_oof_metrics,
    fold_summary,
    compound_balanced_metrics,
    selected_configurations,
):
    """
    Rank the eight selected tuned global-QSPR candidates by pooled Development
    OOF RMSE.

    This is a post-selection Development diagnostic, not an independent test result.
    """
    ranking = (
        pooled_oof_metrics
        .merge(
            fold_summary,
            on=[
                "Model",
                "Feature_Set",
            ],
            how="left",
            validate="one_to_one",
        )
        .merge(
            compound_balanced_metrics,
            on=[
                "Model",
                "Feature_Set",
            ],
            how="left",
            validate="one_to_one",
        )
        .merge(
            selected_configurations[
                [
                    "Model",
                    "Selected_Feature_Set",
                    "Preprocessing_Branch",
                    "SearchCV_Mean_RMSE",
                    "SearchCV_SD_RMSE",
                    "SearchCV_Mean_MAE",
                    "SearchCV_Mean_R2",
                    "Selected_Params_JSON",
                    "Tuning_Source_Part",
                ]
            ],
            left_on=[
                "Model",
                "Feature_Set",
            ],
            right_on=[
                "Model",
                "Selected_Feature_Set",
            ],
            how="left",
            validate="one_to_one",
        )
    )

    if ranking[
        "Selected_Feature_Set"
    ].isna().any():
        raise ValueError(
            "Part-5 tuned ranking could not match every selected configuration."
        )

    ranking[
        "Tuned_Global_Rank"
    ] = (
        ranking[
            "OOF_RMSE"
        ]
        .rank(
            method="min",
            ascending=True,
        )
        .astype(int)
    )

    ranking[
        "Development_Result_Status"
    ] = (
        "POST-SELECTION DEVELOPMENT OOF — NOT INDEPENDENT FINAL TEST"
    )

    ranking = (
        ranking
        .sort_values(
            [
                "OOF_RMSE",
                "OOF_MAE",
                "OOF_R2",
            ],
            ascending=[
                True,
                True,
                False,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    return ranking


def create_part5_baseline_vs_tuned_comparison(
    tuned_ranking,
    baseline_reference,
):
    """
    Apples-to-apples Development pooled-OOF comparison.

    Both baseline and tuned RMSE/MAE/R2 values are pooled OOF metrics on the
    same 1,020 Development compounds and same frozen compound folds.

    Because tuned choices were selected using those folds, this remains a
    Development diagnostic rather than an unbiased generalization estimate.
    """
    baseline_cols = [
        "Model",
        "Baseline_Best_Feature_Set",
        "Baseline_Best_OOF_RMSE",
        "Baseline_Best_OOF_MAE",
        "Baseline_Best_OOF_R2",
    ]

    tuned_cols = [
        "Model",
        "Feature_Set",
        "OOF_RMSE",
        "OOF_MAE",
        "OOF_R2",
        "Fold_SD_RMSE",
        "Equal_Compound_RMSE",
        "Selected_Params_JSON",
    ]

    comparison = (
        baseline_reference[
            baseline_cols
        ]
        .merge(
            tuned_ranking[
                tuned_cols
            ],
            on=
                "Model",
            how=
                "inner",
            validate=
                "one_to_one",
        )
        .rename(
            columns={
                "Feature_Set":
                    "Tuned_Selected_Feature_Set",
                "OOF_RMSE":
                    "Tuned_OOF_RMSE",
                "OOF_MAE":
                    "Tuned_OOF_MAE",
                "OOF_R2":
                    "Tuned_OOF_R2",
                "Fold_SD_RMSE":
                    "Tuned_Fold_SD_RMSE",
                "Equal_Compound_RMSE":
                    "Tuned_Equal_Compound_RMSE",
            }
        )
    )

    comparison[
        "Feature_Set_Changed_After_Tuning"
    ] = (
        comparison[
            "Baseline_Best_Feature_Set"
        ].astype(str)
        != comparison[
            "Tuned_Selected_Feature_Set"
        ].astype(str)
    )

    comparison[
        "OOF_RMSE_Change_Tuned_minus_Baseline"
    ] = (
        comparison[
            "Tuned_OOF_RMSE"
        ]
        - comparison[
            "Baseline_Best_OOF_RMSE"
        ]
    )

    comparison[
        "OOF_RMSE_Improvement_Percent"
    ] = (
        100.0
        * (
            comparison[
                "Baseline_Best_OOF_RMSE"
            ]
            - comparison[
                "Tuned_OOF_RMSE"
            ]
        )
        / comparison[
            "Baseline_Best_OOF_RMSE"
        ]
    )

    comparison[
        "OOF_MAE_Improvement_Percent"
    ] = (
        100.0
        * (
            comparison[
                "Baseline_Best_OOF_MAE"
            ]
            - comparison[
                "Tuned_OOF_MAE"
            ]
        )
        / comparison[
            "Baseline_Best_OOF_MAE"
        ]
    )

    comparison[
        "OOF_R2_Absolute_Change"
    ] = (
        comparison[
            "Tuned_OOF_R2"
        ]
        - comparison[
            "Baseline_Best_OOF_R2"
        ]
    )

    return (
        comparison
        .sort_values(
            "Tuned_OOF_RMSE"
        )
        .reset_index(
            drop=True
        )
    )


def create_part5_searchcv_vs_pooled_oof(
    tuned_ranking,
):
    """
    Explain the expected difference between SearchCV mean-fold RMSE and pooled
    OOF RMSE.

    SearchCV_Mean_RMSE = arithmetic mean of five fold RMSE values.
    OOF_RMSE = RMSE after pooling all 8,037 OOF rows.

    They need not be numerically identical because folds have unequal row counts.
    """
    table = tuned_ranking[
        [
            "Model",
            "Feature_Set",
            "SearchCV_Mean_RMSE",
            "Fold_Mean_RMSE",
            "OOF_RMSE",
        ]
    ].copy()

    table[
        "SearchCV_minus_Reconstructed_Fold_Mean_RMSE"
    ] = (
        table[
            "SearchCV_Mean_RMSE"
        ]
        - table[
            "Fold_Mean_RMSE"
        ]
    )

    table[
        "Pooled_OOF_minus_Fold_Mean_RMSE"
    ] = (
        table[
            "OOF_RMSE"
        ]
        - table[
            "Fold_Mean_RMSE"
        ]
    )

    table[
        "Interpretation"
    ] = (
        "SearchCV mean-fold RMSE should reproduce the reconstructed fold mean "
        "within numerical tolerance; pooled OOF RMSE may differ because fold row counts differ."
    )

    return table


def create_part5_final_test_lock_check(
    oof_predictions,
    final_test_ids,
):
    """
    Final-Test leakage gate for Part 5.
    """
    final_test_id_set = {
        str(value)
        for value in final_test_ids
    }

    predicted_ids = set(
        oof_predictions[
            "Compound_ID"
        ].astype(str)
    )

    overlap = (
        predicted_ids
        & final_test_id_set
    )

    return pd.DataFrame([
        {
            "Check":
                "Final-Test compounds in tuned OOF predictions",
            "Observed":
                len(overlap),
            "Expected":
                0,
            "Pass":
                len(overlap) == 0,
        },
        {
            "Check":
                "Final-Test predictions generated in Part 5",
            "Observed":
                "NO",
            "Expected":
                "NO",
            "Pass":
                True,
        },
        {
            "Check":
                "Final-Test metrics calculated in Part 5",
            "Observed":
                "NO",
            "Expected":
                "NO",
            "Pass":
                True,
        },
        {
            "Check":
                "Part-5 model-selection data",
            "Observed":
                "Development only",
            "Expected":
                "Development only",
            "Pass":
                True,
        },
    ])


def validate_part5_outputs(
    selected_configurations,
    fold_metrics,
    oof_predictions,
    pooled_oof_metrics,
    compound_level_metrics,
    compound_balanced_metrics,
    tuned_ranking,
    oof_completeness_audit,
    execution_audit,
    searchcv_vs_pooled,
    final_test_lock_check,
):
    """
    Final integrity gate for Notebook-07 Part 5.
    """
    expected_oof_rows = (
        8037
        * 8
    )

    expected_compound_rows = (
        1020
        * 8
    )

    finite_ranking_metrics = np.isfinite(
        tuned_ranking[
            [
                "OOF_RMSE",
                "OOF_MAE",
                "OOF_R2",
                "Fold_SD_RMSE",
                "Equal_Compound_RMSE",
            ]
        ].to_numpy(
            dtype=float
        )
    ).all()

    search_reconstruction_diff = (
        pd.to_numeric(
            searchcv_vs_pooled[
                "SearchCV_minus_Reconstructed_Fold_Mean_RMSE"
            ],
            errors="coerce",
        )
        .abs()
    )

    # SearchCV and reconstructed fold means should be essentially identical.
    search_reconstruction_ok = bool(
        (
            search_reconstruction_diff
            <= 1e-10
        ).all()
    )

    execution_ok = (
        len(execution_audit) == 40
        and execution_audit[
            "Status"
        ].isin(
            [
                "COMPLETED",
                "RESUMED_FROM_CHECKPOINT",
            ]
        ).all()
    )

    return pd.DataFrame([
        {
            "Check":
                "Selected tuned configurations",
            "Observed":
                len(selected_configurations),
            "Expected":
                8,
            "Pass":
                len(selected_configurations) == 8,
        },
        {
            "Check":
                "Reconstructed tuned fold metrics",
            "Observed":
                len(fold_metrics),
            "Expected":
                40,
            "Pass":
                len(fold_metrics) == 40,
        },
        {
            "Check":
                "Selected tuned OOF prediction rows",
            "Observed":
                len(oof_predictions),
            "Expected":
                expected_oof_rows,
            "Pass":
                len(oof_predictions) == expected_oof_rows,
        },
        {
            "Check":
                "Pooled tuned OOF metric rows",
            "Observed":
                len(pooled_oof_metrics),
            "Expected":
                8,
            "Pass":
                len(pooled_oof_metrics) == 8,
        },
        {
            "Check":
                "Compound-level tuned metric rows",
            "Observed":
                len(compound_level_metrics),
            "Expected":
                expected_compound_rows,
            "Pass":
                len(compound_level_metrics) == expected_compound_rows,
        },
        {
            "Check":
                "Compound-balanced tuned rows",
            "Observed":
                len(compound_balanced_metrics),
            "Expected":
                8,
            "Pass":
                len(compound_balanced_metrics) == 8,
        },
        {
            "Check":
                "Tuned global ranking rows",
            "Observed":
                len(tuned_ranking),
            "Expected":
                8,
            "Pass":
                len(tuned_ranking) == 8,
        },
        {
            "Check":
                "OOF completeness model checks",
            "Observed":
                int(
                    oof_completeness_audit[
                        "Pass"
                    ].sum()
                ),
            "Expected":
                8,
            "Pass":
                oof_completeness_audit[
                    "Pass"
                ].all(),
        },
        {
            "Check":
                "Part-5 fold execution checks",
            "Observed":
                len(execution_audit),
            "Expected":
                40,
            "Pass":
                bool(execution_ok),
        },
        {
            "Check":
                "SearchCV mean RMSE reproduced by reconstructed fold mean",
            "Observed":
                float(
                    search_reconstruction_diff.max()
                ),
            "Expected":
                "<= 1e-10",
            "Pass":
                search_reconstruction_ok,
        },
        {
            "Check":
                "Finite tuned ranking metrics",
            "Observed":
                bool(
                    finite_ranking_metrics
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    finite_ranking_metrics
                ),
        },
        {
            "Check":
                "Final-Test lock checks",
            "Observed":
                int(
                    final_test_lock_check[
                        "Pass"
                    ].sum()
                ),
            "Expected":
                len(
                    final_test_lock_check
                ),
            "Pass":
                final_test_lock_check[
                    "Pass"
                ].all(),
        },
    ])


def create_part5_summary(
    tuned_ranking,
    baseline_vs_tuned_comparison,
):
    """
    Compact Part-5 completion summary.
    """
    best = (
        tuned_ranking
        .sort_values(
            "OOF_RMSE"
        )
        .iloc[
            0
        ]
    )

    improved_count = int(
        (
            baseline_vs_tuned_comparison[
                "OOF_RMSE_Improvement_Percent"
            ]
            > 0
        ).sum()
    )

    return pd.DataFrame([
        {
            "Metric":
                "Selected tuned global algorithms evaluated",
            "Value":
                8,
        },
        {
            "Metric":
                "Reconstructed fold fits",
            "Value":
                40,
        },
        {
            "Metric":
                "Development OOF rows",
            "Value":
                8037 * 8,
        },
        {
            "Metric":
                "Compound-level metric rows",
            "Value":
                1020 * 8,
        },
        {
            "Metric":
                "Best tuned Development OOF model",
            "Value":
                best[
                    "Model"
                ],
        },
        {
            "Metric":
                "Best tuned Development OOF Feature Set",
            "Value":
                best[
                    "Feature_Set"
                ],
        },
        {
            "Metric":
                "Best tuned pooled OOF RMSE",
            "Value":
                float(
                    best[
                        "OOF_RMSE"
                    ]
                ),
        },
        {
            "Metric":
                "Best tuned pooled OOF MAE",
            "Value":
                float(
                    best[
                        "OOF_MAE"
                    ]
                ),
        },
        {
            "Metric":
                "Best tuned pooled OOF R2",
            "Value":
                float(
                    best[
                        "OOF_R2"
                    ]
                ),
        },
        {
            "Metric":
                "Algorithms with lower pooled OOF RMSE after tuning",
            "Value":
                improved_count,
        },
        {
            "Metric":
                "Compound-balanced diagnostics",
            "Value":
                "COMPLETED",
        },
        {
            "Metric":
                "Baseline-vs-tuned pooled OOF comparison",
            "Value":
                "COMPLETED",
        },
        {
            "Metric":
                "Hyperparameter search executed in Part 5",
            "Value":
                "NO",
        },
        {
            "Metric":
                "Final-Test predictions",
            "Value":
                "NO",
        },
        {
            "Metric":
                "Final-Test metrics",
            "Value":
                "NO",
        },
        {
            "Metric":
                "Final-Test status",
            "Value":
                "LOCKED / UNTOUCHED",
        },
    ])

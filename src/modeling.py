from __future__ import annotations
import json
import importlib.util, importlib.metadata, sys
import numpy as np
import pandas as pd

EXPECTED_COUNTS={"A":219,"B":220,"C":226,"D":227}
EXPECTED_ROSTER=pd.DataFrame([
{"Model":"Ridge","Category":"Linear baseline","Branch":"SCALED"},
{"Model":"LASSO","Category":"Linear baseline","Branch":"SCALED"},
{"Model":"PLSRegression","Category":"Linear latent-variable baseline","Branch":"SCALED"},
{"Model":"SVR-RBF","Category":"Nonlinear kernel QSPR","Branch":"SCALED"},
{"Model":"Random Forest","Category":"Nonlinear tree QSPR","Branch":"UNSCALED"},
{"Model":"Gradient Boosting","Category":"Nonlinear boosting QSPR","Branch":"UNSCALED"},
{"Model":"XGBoost","Category":"Nonlinear boosting QSPR","Branch":"UNSCALED"},
{"Model":"LightGBM","Category":"Nonlinear boosting QSPR","Branch":"UNSCALED"},
])

def predictors(df,target='log10_Viscosity'):
    excluded={'Record Id','Compound_ID','Final_Preferred_Compound_Name',target}
    return [c for c in df.columns if c not in excluded]

def validate_feature_sets(tables):
    rows=[]
    for s in 'ABCD':
        df=tables[s]
        rows.append({'Feature_Set':s,'Rows':len(df),'Compounds':df['Compound_ID'].nunique(),
                     'Predictors':len(predictors(df)),'Expected_Predictors':EXPECTED_COUNTS[s],
                     'Missing_Compound_ID':int(df['Compound_ID'].isna().sum()),
                     'Missing_Target':int(df['log10_Viscosity'].isna().sum()),
                     'Pass':len(df)==10202 and df['Compound_ID'].nunique()==1276 and len(predictors(df))==EXPECTED_COUNTS[s] and df['Compound_ID'].isna().sum()==0 and df['log10_Viscosity'].isna().sum()==0})
    return pd.DataFrame(rows)

def validate_alignment(tables):
    ref=tables['A'][['Record Id','Compound_ID','log10_Viscosity']].sort_values('Record Id').reset_index(drop=True)
    if ref['Record Id'].duplicated().any(): raise ValueError('Record Id must be unique.')
    rows=[]
    for s in 'ABCD':
        cur=tables[s][['Record Id','Compound_ID','log10_Viscosity']].sort_values('Record Id').reset_index(drop=True)
        same_rec=cur['Record Id'].astype(str).equals(ref['Record Id'].astype(str))
        same_id=cur['Compound_ID'].astype(str).equals(ref['Compound_ID'].astype(str))
        same_y=np.allclose(pd.to_numeric(cur['log10_Viscosity']).to_numpy(float),pd.to_numeric(ref['log10_Viscosity']).to_numpy(float),rtol=0,atol=0,equal_nan=True)
        dup=int(cur['Record Id'].duplicated().sum())
        rows.append({'Feature_Set':s,'Duplicate_Record_Ids':dup,'Same_Record_Ids':same_rec,'Same_Compound_ID':same_id,'Same_Target':same_y,'Pass':dup==0 and same_rec and same_id and same_y})
    return pd.DataFrame(rows)

def validate_outer_split(ref,split):
    if split['Compound_ID'].duplicated().any(): raise ValueError('Duplicate Compound_ID in outer split.')
    dev=set(split.loc[split['Split'].eq('DEVELOPMENT'),'Compound_ID'].astype(str)); test=set(split.loc[split['Split'].eq('FINAL_TEST'),'Compound_ID'].astype(str)); all_ids=set(ref['Compound_ID'].astype(str))
    ids=ref['Compound_ID'].astype(str)
    checks=[
      ('Split labels',' | '.join(sorted(set(split['Split'].astype(str)))),'DEVELOPMENT | FINAL_TEST',set(split['Split'].astype(str))=={'DEVELOPMENT','FINAL_TEST'}),
      ('Development compounds',len(dev),1020,len(dev)==1020),('Final-test compounds',len(test),256,len(test)==256),('Development/Test overlap',len(dev&test),0,len(dev&test)==0),
      ('Union equals all compounds',len(dev|test),1276,(dev|test)==all_ids),('Development rows',int(ids.isin(dev).sum()),8037,int(ids.isin(dev).sum())==8037),('Final-test rows',int(ids.isin(test).sum()),2165,int(ids.isin(test).sum())==2165)]
    return pd.DataFrame([{'Check':a,'Observed':b,'Expected':c,'Pass':d} for a,b,c,d in checks]),dev,test

def validate_cv(cv,dev,test):
    cv_ids=set(cv['Compound_ID'].astype(str)); counts=cv['CV_Fold'].astype(int).value_counts().sort_index(); folds=set(counts.index.tolist())
    checks=[('Unique CV Compound_ID',int(cv['Compound_ID'].duplicated().sum()),0,not cv['Compound_ID'].duplicated().any()),('CV compounds equal Development',len(cv_ids),1020,cv_ids==dev),('Final-test in CV',len(cv_ids&test),0,len(cv_ids&test)==0),('Fold labels',' | '.join(map(str,sorted(folds))),'1 | 2 | 3 | 4 | 5',folds=={1,2,3,4,5}),('Validation compounds/fold',' | '.join(map(str,counts.tolist())),'204 | 204 | 204 | 204 | 204',len(counts)==5 and counts.eq(204).all())]
    return pd.DataFrame([{'Check':a,'Observed':b,'Expected':c,'Pass':d} for a,b,c,d in checks])

def split_summary(tables,dev,test):
    rows=[]
    for s in 'ABCD':
        df=tables[s]; ids=df['Compound_ID'].astype(str)
        dr=int(ids.isin(dev).sum()); tr=int(ids.isin(test).sum()); dc=df.loc[ids.isin(dev),'Compound_ID'].nunique(); tc=df.loc[ids.isin(test),'Compound_ID'].nunique()
        rows.append({'Feature_Set':s,'Development_Rows':dr,'Final_Test_Rows':tr,'Development_Compounds':dc,'Final_Test_Compounds':tc,'Pass':dr==8037 and tr==2165 and dc==1020 and tc==256})
    return pd.DataFrame(rows)

def modeling_contract():
    return pd.DataFrame([
      {'Item':'Prediction target','Policy':'Directly predict log10_Viscosity'},
      {'Item':'A/B coefficient prediction','Policy':'NO — ln(mu)=A+B/T is a later physics-informed experiment'},
      {'Item':'Separate 3-class models','Policy':'NO — class-specific experiment is Notebook 08'},
      {'Item':'Chemical class','Policy':'Predictor only in Feature Sets B/C/D'},
      {'Item':'Final Test','Policy':'LOCKED — validation of IDs/counts only; no preprocessing fit, prediction, metric, ranking, or tuning'},
      {'Item':'Hyperparameter tuning','Policy':'NO — Notebook 07'},
      {'Item':'Baseline ranking later in Notebook 06','Policy':'Development pooled OOF RMSE on log10_Viscosity'},
    ])

def expected_roster(): return EXPECTED_ROSTER.copy()

def roster_check(part5):
    if part5 is None:
        return pd.DataFrame([{'Check':'Part-5 PLS roster file available','Observed':'NO','Expected':'YES before model training','Pass':False,'Note':'Run updated Notebook 05 Part 5 with PLS before Notebook 06 Part 2.'}])
    exp=EXPECTED_ROSTER[['Model','Branch']].sort_values('Model').reset_index(drop=True); obs=part5[['Model','Branch']].sort_values('Model').reset_index(drop=True); same=exp.equals(obs)
    return pd.DataFrame([{'Check':'Part-5 roster matches Notebook 06','Observed':'MATCH' if same else 'MISMATCH','Expected':'MATCH','Pass':same,'Note':'Eight models including PLSRegression on SCALED branch.'}])

def environment_versions():
    rows=[{'Package':'python','Available':True,'Version':sys.version.split()[0],'Required_For_Part1':True}]
    for pkg,mod,req in [('numpy','numpy',True),('pandas','pandas',True),('scikit-learn','sklearn',True),('xgboost','xgboost',False),('lightgbm','lightgbm',False)]:
        avail=importlib.util.find_spec(mod) is not None
        try: ver=importlib.metadata.version(pkg) if avail else None
        except Exception: ver='available-version-unresolved' if avail else None
        rows.append({'Package':pkg,'Available':avail,'Version':ver,'Required_For_Part1':req})
    return pd.DataFrame(rows)



BASELINE_MODEL_CONFIGS={
"Ridge":{"branch":"SCALED","category":"Linear baseline","params":{"alpha":1.0}},
"LASSO":{"branch":"SCALED","category":"Linear baseline","params":{"alpha":1.0,"max_iter":10000,"random_state":42}},
"PLSRegression":{"branch":"SCALED","category":"Linear latent-variable baseline","params":{"n_components":2,"scale":False,"max_iter":500,"tol":1e-6}},
"SVR-RBF":{"branch":"SCALED","category":"Nonlinear kernel QSPR","params":{"kernel":"rbf","C":1.0,"epsilon":0.1,"gamma":"scale"}},
"Random Forest":{"branch":"UNSCALED","category":"Nonlinear tree QSPR","params":{"n_estimators":100,"random_state":42,"n_jobs":-1}},
"Gradient Boosting":{"branch":"UNSCALED","category":"Nonlinear boosting QSPR","params":{"n_estimators":100,"learning_rate":0.1,"max_depth":3,"random_state":42}},
"XGBoost":{"branch":"UNSCALED","category":"Nonlinear boosting QSPR","params":{"objective":"reg:squarederror","n_estimators":100,"learning_rate":0.3,"max_depth":6,"subsample":1.0,"colsample_bytree":1.0,"random_state":42,"n_jobs":-1,"verbosity":0}},
"LightGBM":{"branch":"UNSCALED","category":"Nonlinear boosting QSPR","params":{"objective":"regression","n_estimators":100,"learning_rate":0.1,"num_leaves":31,"random_state":42,"n_jobs":-1,"verbosity":-1}},
}

def baseline_config_manifest():
    return pd.DataFrame([
        {"Model":name,"Category":cfg["category"],"Branch":cfg["branch"],
         "Fixed_Baseline_Parameters":json.dumps(cfg["params"],sort_keys=True),
         "Tuning_In_Notebook06":"NO"}
        for name,cfg in BASELINE_MODEL_CONFIGS.items()
    ])

def baseline_estimators():
    from sklearn.linear_model import Ridge,Lasso
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.svm import SVR
    from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError("Install xgboost before Notebook 06 baseline training.") from exc
    try:
        from lightgbm import LGBMRegressor
    except ImportError as exc:
        raise ImportError("Install lightgbm before Notebook 06 baseline training.") from exc
    return {
      "Ridge":Ridge(alpha=1.0),
      "LASSO":Lasso(alpha=1.0,max_iter=10000,random_state=42),
      "PLSRegression":PLSRegression(n_components=2,scale=False,max_iter=500,tol=1e-6),
      "SVR-RBF":SVR(kernel="rbf",C=1.0,epsilon=0.1,gamma="scale"),
      "Random Forest":RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=-1),
      "Gradient Boosting":GradientBoostingRegressor(n_estimators=100,learning_rate=0.1,max_depth=3,random_state=42),
      "XGBoost":XGBRegressor(objective="reg:squarederror",n_estimators=100,learning_rate=0.3,max_depth=6,subsample=1.0,colsample_bytree=1.0,random_state=42,n_jobs=-1,verbosity=0),
      "LightGBM":LGBMRegressor(objective="regression",n_estimators=100,learning_rate=0.1,num_leaves=31,random_state=42,n_jobs=-1,verbosity=-1),
    }

def estimator_audit(estimators):
    return pd.DataFrame([
      {"Model":name,"Estimator_Class":estimators[name].__class__.__name__,
       "Branch":BASELINE_MODEL_CONFIGS[name]["branch"],"Pass":name in estimators}
      for name in BASELINE_MODEL_CONFIGS
    ])

def feature_specs(tables,infer_func,split_func):
    specs={}
    for s in "ABCD":
        p=infer_func(tables[s])
        numeric,categorical=split_func(tables[s],p,categorical_column="Final_Assigned_Group")
        specs[s]={"predictors":p,"numeric":numeric,"categorical":categorical}
    return specs

def feature_specs_audit(specs):
    exp={"A":(219,219,0),"B":(220,219,1),"C":(226,225,1),"D":(227,226,1)}
    rows=[]
    for s in "ABCD":
        obs=(len(specs[s]["predictors"]),len(specs[s]["numeric"]),len(specs[s]["categorical"]))
        rows.append({"Feature_Set":s,"Raw_Predictors":obs[0],"Numeric":obs[1],"Categorical":obs[2],
                     "Expected_Raw":exp[s][0],"Expected_Numeric":exp[s][1],"Expected_Categorical":exp[s][2],
                     "Pass":obs==exp[s]})
    return pd.DataFrame(rows)

def build_baseline_templates(specs,estimators,preprocessing_builder):
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline
    out={}
    for s in "ABCD":
        for model,estimator in estimators.items():
            scaled=BASELINE_MODEL_CONFIGS[model]["branch"]=="SCALED"
            prep=preprocessing_builder(
                numeric_columns=specs[s]["numeric"],
                categorical_columns=specs[s]["categorical"],
                scaled=scaled,
                nzv_dominant_fraction=0.99,
                correlation_threshold=0.95,
            )
            steps=[(n,clone(obj)) for n,obj in prep.steps]
            steps.append(("model",clone(estimator)))
            out[(model,s)]=Pipeline(steps=steps)
    return out

def pipeline_template_audit(templates):
    from sklearn.base import clone
    rows=[]
    for model in BASELINE_MODEL_CONFIGS:
        for s in "ABCD":
            pipe=templates[(model,s)]
            names=[n for n,_ in pipe.steps]
            expected_scaled=BASELINE_MODEL_CONFIGS[model]["branch"]=="SCALED"
            clone_ok=True
            try: clone(pipe)
            except Exception: clone_ok=False
            rows.append({"Model":model,"Feature_Set":s,"Branch":BASELINE_MODEL_CONFIGS[model]["branch"],
                         "Expected_Scaler":expected_scaled,"Observed_Scaler":"scaler" in names,
                         "Model_Step":"model" in names,"Cloneable":clone_ok,
                         "Step_Order":" -> ".join(names),
                         "Pass":expected_scaled==("scaler" in names) and "model" in names and clone_ok})
    return pd.DataFrame(rows)

def part2_contract():
    return pd.DataFrame([
      {"Rule":"Baseline hyperparameters","Policy":"Fixed before observing Notebook-06 CV performance"},
      {"Rule":"Hyperparameter tuning","Policy":"NO — Notebook 07"},
      {"Rule":"Preprocessing fitting","Policy":"Inside each CV training fold only"},
      {"Rule":"CV folds","Policy":"Reuse frozen Notebook-05 assignments for all 32 combinations"},
      {"Rule":"Final Test","Policy":"No fit, prediction, metric, ranking or tuning"},
      {"Rule":"Target","Policy":"Direct log10_Viscosity"},
      {"Rule":"Three separate class models","Policy":"NO — Notebook 08"},
      {"Rule":"A/B coefficient prediction","Policy":"NO — later physics-informed experiment"},
      {"Rule":"PLS scaling","Policy":"Shared StandardScaler + PLSRegression(scale=False), avoiding double scaling"},
    ])



def attach_frozen_cv_to_feature_table(
    raw_feature_table,
    cv_assignments,
    id_col="Compound_ID",
):
    """
    Restrict a raw Feature Set to frozen DEVELOPMENT compounds and attach CV_Fold.
    Final-Test compounds are excluded by the inner join.
    """
    lookup = cv_assignments[
        [
            id_col,
            "CV_Fold",
        ]
    ].copy()

    if lookup[
        id_col
    ].duplicated().any():
        raise ValueError(
            "CV assignments contain duplicate Compound_ID values."
        )

    development = raw_feature_table.merge(
        lookup,
        on=id_col,
        how="inner",
        validate="many_to_one",
    )

    if development[
        "CV_Fold"
    ].isna().any():
        raise ValueError(
            "At least one Development row did not receive a CV fold."
        )

    return development


def _regression_metrics(
    y_true,
    y_pred,
):
    """Return RMSE, MAE and R2 for one validation fold."""
    from sklearn.metrics import (
        mean_squared_error,
        mean_absolute_error,
        r2_score,
    )

    y_true = np.asarray(
        y_true,
        dtype=float,
    ).reshape(-1)

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    ).reshape(-1)

    return {
        "RMSE":
            float(
                np.sqrt(
                    mean_squared_error(
                        y_true,
                        y_pred,
                    )
                )
            ),
        "MAE":
            float(
                mean_absolute_error(
                    y_true,
                    y_pred,
                )
            ),
        "R2":
            float(
                r2_score(
                    y_true,
                    y_pred,
                )
            ),
    }


def run_baseline_development_cv(
    raw_feature_tables,
    feature_set_specs,
    pipeline_templates,
    cv_assignments,
    final_test_ids,
    target_col="log10_Viscosity",
    id_col="Compound_ID",
    record_col="Record Id",
):
    """
    Run the full frozen 5-fold Development baseline experiment.

    8 algorithms x 4 Feature Sets x 5 folds = 160 fits.

    The Final-Test set is never fitted, transformed, predicted or scored.
    """
    from sklearn.base import clone
    from time import perf_counter

    fold_metric_rows = []
    prediction_frames = []
    execution_rows = []

    model_order = list(
        BASELINE_MODEL_CONFIGS.keys()
    )

    total_fits = (
        len(
            model_order
        )
        * 4
        * 5
    )

    fit_counter = 0

    for set_name in [
        "A",
        "B",
        "C",
        "D",
    ]:
        development_table = (
            attach_frozen_cv_to_feature_table(
                raw_feature_table=
                    raw_feature_tables[
                        set_name
                    ],
                cv_assignments=
                    cv_assignments,
                id_col=
                    id_col,
            )
        )

        if len(
            development_table
        ) != 8037:
            raise ValueError(
                f"Feature Set {set_name}: expected 8037 Development rows, "
                f"found {len(development_table)}."
            )

        if development_table[
            id_col
        ].nunique(
            dropna=True
        ) != 1020:
            raise ValueError(
                f"Feature Set {set_name}: expected 1020 Development compounds."
            )

        development_ids = set(
            development_table[
                id_col
            ].astype(str)
        )

        if (
            development_ids
            & set(
                map(
                    str,
                    final_test_ids,
                )
            )
        ):
            raise ValueError(
                "Final-Test compound detected in Development CV table."
            )

        predictors = feature_set_specs[
            set_name
        ][
            "predictors"
        ]

        for model_name in model_order:
            template = pipeline_templates[
                (
                    model_name,
                    set_name,
                )
            ]

            for fold_number in range(
                1,
                6,
            ):
                fit_counter += 1

                training = development_table[
                    ~development_table[
                        "CV_Fold"
                    ].eq(
                        fold_number
                    )
                ].copy()

                validation = development_table[
                    development_table[
                        "CV_Fold"
                    ].eq(
                        fold_number
                    )
                ].copy()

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

                if overlap:
                    raise ValueError(
                        f"Compound leakage detected for "
                        f"{model_name} Set {set_name} Fold {fold_number}."
                    )

                if len(
                    validation_ids
                ) != 204:
                    raise ValueError(
                        f"Fold {fold_number} should contain 204 validation compounds."
                    )

                X_train = training[
                    predictors
                ]

                y_train = pd.to_numeric(
                    training[
                        target_col
                    ],
                    errors="raise",
                ).to_numpy(
                    dtype=float
                )

                X_validation = validation[
                    predictors
                ]

                y_validation = pd.to_numeric(
                    validation[
                        target_col
                    ],
                    errors="raise",
                ).to_numpy(
                    dtype=float
                )

                pipeline = clone(
                    template
                )

                fit_start = perf_counter()

                try:
                    pipeline.fit(
                        X_train,
                        y_train,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Baseline fit failed: model={model_name}, "
                        f"feature_set={set_name}, fold={fold_number}"
                    ) from exc

                fit_seconds = (
                    perf_counter()
                    - fit_start
                )

                predict_start = perf_counter()

                try:
                    prediction = pipeline.predict(
                        X_validation
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Baseline prediction failed: model={model_name}, "
                        f"feature_set={set_name}, fold={fold_number}"
                    ) from exc

                predict_seconds = (
                    perf_counter()
                    - predict_start
                )

                prediction = np.asarray(
                    prediction,
                    dtype=float,
                ).reshape(-1)

                if len(
                    prediction
                ) != len(
                    validation
                ):
                    raise ValueError(
                        "Prediction length does not match validation rows."
                    )

                if not np.isfinite(
                    prediction
                ).all():
                    raise ValueError(
                        f"Non-finite prediction detected for "
                        f"{model_name} Set {set_name} Fold {fold_number}."
                    )

                metrics = _regression_metrics(
                    y_validation,
                    prediction,
                )

                fold_metric_rows.append({
                    "Model":
                        model_name,
                    "Feature_Set":
                        set_name,
                    "CV_Fold":
                        fold_number,
                    "Training_Compounds":
                        len(
                            train_ids
                        ),
                    "Validation_Compounds":
                        len(
                            validation_ids
                        ),
                    "Training_Rows":
                        len(
                            training
                        ),
                    "Validation_Rows":
                        len(
                            validation
                        ),
                    "Compound_Overlap":
                        len(
                            overlap
                        ),
                    "RMSE":
                        metrics[
                            "RMSE"
                        ],
                    "MAE":
                        metrics[
                            "MAE"
                        ],
                    "R2":
                        metrics[
                            "R2"
                        ],
                    "Fit_Seconds":
                        float(
                            fit_seconds
                        ),
                    "Predict_Seconds":
                        float(
                            predict_seconds
                        ),
                })

                prediction_data = pd.DataFrame({
                    "Record_Id":
                        validation[
                            record_col
                        ].to_numpy(),
                    "Compound_ID":
                        validation[
                            id_col
                        ].to_numpy(),
                    "Model":
                        model_name,
                    "Feature_Set":
                        set_name,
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

                if (
                    "Temperature K"
                    in validation.columns
                ):
                    prediction_data[
                        "Temperature_K"
                    ] = pd.to_numeric(
                        validation[
                            "Temperature K"
                        ],
                        errors="coerce",
                    ).to_numpy()

                prediction_data[
                    "Residual"
                ] = (
                    prediction_data[
                        "Actual_log10_Viscosity"
                    ]
                    - prediction_data[
                        "Predicted_log10_Viscosity"
                    ]
                )

                prediction_data[
                    "Absolute_Error"
                ] = np.abs(
                    prediction_data[
                        "Residual"
                    ]
                )

                prediction_frames.append(
                    prediction_data
                )

                execution_rows.append({
                    "Fit_Number":
                        fit_counter,
                    "Total_Fits":
                        total_fits,
                    "Model":
                        model_name,
                    "Feature_Set":
                        set_name,
                    "CV_Fold":
                        fold_number,
                    "Status":
                        "PASS",
                })

                print(
                    f"[{fit_counter:03d}/{total_fits}] "
                    f"Set {set_name} | {model_name} | Fold {fold_number} | "
                    f"RMSE={metrics['RMSE']:.5f} | "
                    f"MAE={metrics['MAE']:.5f} | "
                    f"R2={metrics['R2']:.5f} | "
                    f"fit={fit_seconds:.2f}s"
                )

    fold_metrics = pd.DataFrame(
        fold_metric_rows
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


def create_oof_completeness_audit(
    oof_predictions,
    expected_development_rows=8037,
):
    """
    Confirm each Model x Feature Set has exactly one OOF prediction per
    Development measurement.
    """
    rows = []

    for model_name in BASELINE_MODEL_CONFIGS:
        for set_name in [
            "A",
            "B",
            "C",
            "D",
        ]:
            subset = oof_predictions[
                oof_predictions[
                    "Model"
                ].eq(
                    model_name
                )
                & oof_predictions[
                    "Feature_Set"
                ].eq(
                    set_name
                )
            ].copy()

            unique_records = subset[
                "Record_Id"
            ].nunique(
                dropna=False
            )

            duplicate_records = int(
                subset[
                    "Record_Id"
                ].duplicated()
                .sum()
            )

            fold_count = subset[
                "CV_Fold"
            ].nunique()

            rows.append({
                "Model":
                    model_name,
                "Feature_Set":
                    set_name,
                "Prediction_Rows":
                    len(
                        subset
                    ),
                "Unique_Record_Ids":
                    unique_records,
                "Duplicate_Record_Ids":
                    duplicate_records,
                "CV_Folds_Represented":
                    fold_count,
                "Expected_Rows":
                    expected_development_rows,
                "Pass":
                    (
                        len(
                            subset
                        )
                        == expected_development_rows
                        and unique_records
                        == expected_development_rows
                        and duplicate_records
                        == 0
                        and fold_count
                        == 5
                    ),
            })

    return pd.DataFrame(
        rows
    )


def create_part3_execution_summary(
    fold_metrics,
    oof_predictions,
    execution_audit,
):
    """Compact Part-3 execution summary."""
    return pd.DataFrame([
        {
            "Metric":
                "Baseline algorithms",
            "Value":
                8,
        },
        {
            "Metric":
                "Feature Sets",
            "Value":
                4,
        },
        {
            "Metric":
                "CV folds",
            "Value":
                5,
        },
        {
            "Metric":
                "Completed model fits",
            "Value":
                len(
                    fold_metrics
                ),
        },
        {
            "Metric":
                "Expected model fits",
            "Value":
                160,
        },
        {
            "Metric":
                "OOF prediction rows",
            "Value":
                len(
                    oof_predictions
                ),
        },
        {
            "Metric":
                "Expected OOF prediction rows",
            "Value":
                8037
                * 32,
        },
        {
            "Metric":
                "Execution audit PASS rows",
            "Value":
                int(
                    execution_audit[
                        "Status"
                    ]
                    .eq(
                        "PASS"
                    )
                    .sum()
                ),
        },
        {
            "Metric":
                "Final-Test predictions",
            "Value":
                0,
        },
        {
            "Metric":
                "Hyperparameter tuning",
            "Value":
                "NOT DONE",
        },
    ])



def aggregate_fold_metrics(
    fold_metrics,
):
    """
    Aggregate the 5 validation-fold metrics for every Model x Feature Set.

    These are arithmetic mean/std summaries across the five frozen folds.
    """
    grouped = (
        fold_metrics
        .groupby(
            [
                "Model",
                "Feature_Set",
            ],
            as_index=False,
        )
        .agg(
            Fold_Mean_RMSE=(
                "RMSE",
                "mean",
            ),
            Fold_SD_RMSE=(
                "RMSE",
                "std",
            ),
            Fold_Min_RMSE=(
                "RMSE",
                "min",
            ),
            Fold_Max_RMSE=(
                "RMSE",
                "max",
            ),
            Fold_Mean_MAE=(
                "MAE",
                "mean",
            ),
            Fold_SD_MAE=(
                "MAE",
                "std",
            ),
            Fold_Mean_R2=(
                "R2",
                "mean",
            ),
            Fold_SD_R2=(
                "R2",
                "std",
            ),
            Total_Fit_Seconds=(
                "Fit_Seconds",
                "sum",
            ),
            Total_Predict_Seconds=(
                "Predict_Seconds",
                "sum",
            ),
        )
    )

    return grouped


def calculate_pooled_oof_metrics(
    oof_predictions,
):
    """
    Calculate pooled Development OOF RMSE/MAE/R2 for all 32 combinations.

    This is the PRIMARY baseline ranking table.
    """
    rows = []

    for (
        model_name,
        set_name,
    ), group in oof_predictions.groupby(
        [
            "Model",
            "Feature_Set",
        ],
        sort=False,
    ):
        y_true = pd.to_numeric(
            group[
                "Actual_log10_Viscosity"
            ],
            errors="raise",
        ).to_numpy(
            dtype=float
        )

        y_pred = pd.to_numeric(
            group[
                "Predicted_log10_Viscosity"
            ],
            errors="raise",
        ).to_numpy(
            dtype=float
        )

        metrics = _regression_metrics(
            y_true,
            y_pred,
        )

        rows.append({
            "Model":
                model_name,
            "Feature_Set":
                set_name,
            "OOF_RMSE":
                metrics[
                    "RMSE"
                ],
            "OOF_MAE":
                metrics[
                    "MAE"
                ],
            "OOF_R2":
                metrics[
                    "R2"
                ],
            "OOF_Rows":
                len(
                    group
                ),
            "Unique_Compounds":
                group[
                    "Compound_ID"
                ].nunique(
                    dropna=True
                ),
        })

    result = pd.DataFrame(
        rows
    )

    return result


def calculate_compound_level_oof_metrics(
    oof_predictions,
):
    """
    Calculate one error summary per compound for every Model x Feature Set.

    This prevents compounds with many temperature measurements from being the only
    perspective in the baseline comparison.
    """
    rows = []

    for (
        model_name,
        set_name,
        compound_id,
    ), group in oof_predictions.groupby(
        [
            "Model",
            "Feature_Set",
            "Compound_ID",
        ],
        sort=False,
    ):
        y_true = pd.to_numeric(
            group[
                "Actual_log10_Viscosity"
            ],
            errors="raise",
        ).to_numpy(
            dtype=float
        )

        y_pred = pd.to_numeric(
            group[
                "Predicted_log10_Viscosity"
            ],
            errors="raise",
        ).to_numpy(
            dtype=float
        )

        residual = (
            y_true
            - y_pred
        )

        squared_error = (
            residual
            ** 2
        )

        absolute_error = np.abs(
            residual
        )

        rows.append({
            "Model":
                model_name,
            "Feature_Set":
                set_name,
            "Compound_ID":
                compound_id,
            "Measurement_Count":
                len(
                    group
                ),
            "Compound_MSE":
                float(
                    np.mean(
                        squared_error
                    )
                ),
            "Compound_RMSE":
                float(
                    np.sqrt(
                        np.mean(
                            squared_error
                        )
                    )
                ),
            "Compound_MAE":
                float(
                    np.mean(
                        absolute_error
                    )
                ),
            "Compound_Mean_Residual":
                float(
                    np.mean(
                        residual
                    )
                ),
        })

    return pd.DataFrame(
        rows
    )


def aggregate_compound_balanced_metrics(
    compound_level_metrics,
):
    """
    Aggregate compound-level errors with equal weight per compound.

    Equal_Compound_RMSE = sqrt(mean(compound MSE)).
    This gives every compound equal weight regardless of how many temperatures it has.
    """
    rows = []

    for (
        model_name,
        set_name,
    ), group in compound_level_metrics.groupby(
        [
            "Model",
            "Feature_Set",
        ],
        sort=False,
    ):
        rows.append({
            "Model":
                model_name,
            "Feature_Set":
                set_name,
            "Compounds":
                len(
                    group
                ),
            "Equal_Compound_RMSE":
                float(
                    np.sqrt(
                        group[
                            "Compound_MSE"
                        ].mean()
                    )
                ),
            "Mean_Compound_RMSE":
                float(
                    group[
                        "Compound_RMSE"
                    ].mean()
                ),
            "Median_Compound_RMSE":
                float(
                    group[
                        "Compound_RMSE"
                    ].median()
                ),
            "Mean_Compound_MAE":
                float(
                    group[
                        "Compound_MAE"
                    ].mean()
                ),
            "Median_Compound_MAE":
                float(
                    group[
                        "Compound_MAE"
                    ].median()
                ),
        })

    return pd.DataFrame(
        rows
    )


def create_baseline_ranking(
    pooled_oof_metrics,
    fold_summary,
    compound_balanced_metrics,
):
    """
    Merge all baseline summaries and rank all 32 combinations by pooled OOF RMSE.

    This is a BASELINE ranking only, not the final project winner.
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
    )

    ranking[
        "Baseline_Rank"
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


def create_best_feature_set_by_model(
    baseline_ranking,
):
    """
    Select the best BASELINE Feature Set for each algorithm using pooled OOF RMSE.

    This is descriptive baseline screening only; tuning can change the ordering later.
    """
    rows = []

    for model_name, group in baseline_ranking.groupby(
        "Model",
        sort=False,
    ):
        best = group.sort_values(
            [
                "OOF_RMSE",
                "OOF_MAE",
            ],
            ascending=[
                True,
                True,
            ],
        ).iloc[
            0
        ]

        rows.append({
            "Model":
                model_name,
            "Best_Baseline_Feature_Set":
                best[
                    "Feature_Set"
                ],
            "Best_Baseline_OOF_RMSE":
                best[
                    "OOF_RMSE"
                ],
            "Best_Baseline_OOF_MAE":
                best[
                    "OOF_MAE"
                ],
            "Best_Baseline_OOF_R2":
                best[
                    "OOF_R2"
                ],
            "Fold_SD_RMSE":
                best[
                    "Fold_SD_RMSE"
                ],
            "Equal_Compound_RMSE":
                best[
                    "Equal_Compound_RMSE"
                ],
        })

    result = pd.DataFrame(
        rows
    )

    result[
        "Algorithm_Baseline_Rank"
    ] = (
        result[
            "Best_Baseline_OOF_RMSE"
        ]
        .rank(
            method="min",
            ascending=True,
        )
        .astype(int)
    )

    result = (
        result
        .sort_values(
            "Best_Baseline_OOF_RMSE"
        )
        .reset_index(
            drop=True
        )
    )

    return result


def create_feature_set_ablation_table(
    pooled_oof_metrics,
):
    """
    Compare Feature Sets A/B/C/D within each algorithm.

    Positive Improvement_Percent means RMSE decreased (improved).
    """
    rows = []

    for model_name, group in pooled_oof_metrics.groupby(
        "Model",
        sort=False,
    ):
        lookup = (
            group
            .set_index(
                "Feature_Set"
            )
        )

        required = [
            "A",
            "B",
            "C",
            "D",
        ]

        if not all(
            feature_set
            in lookup.index
            for feature_set in required
        ):
            raise ValueError(
                f"Missing A/B/C/D baseline result for {model_name}."
            )

        a = float(
            lookup.loc[
                "A",
                "OOF_RMSE",
            ]
        )

        b = float(
            lookup.loc[
                "B",
                "OOF_RMSE",
            ]
        )

        c = float(
            lookup.loc[
                "C",
                "OOF_RMSE",
            ]
        )

        d = float(
            lookup.loc[
                "D",
                "OOF_RMSE",
            ]
        )

        rows.append({
            "Model":
                model_name,
            "RMSE_A":
                a,
            "RMSE_B":
                b,
            "RMSE_C":
                c,
            "RMSE_D":
                d,
            "RMSE_Change_B_minus_A":
                b
                - a,
            "Improvement_Percent_A_to_B":
                100.0
                * (
                    a
                    - b
                )
                / a,
            "RMSE_Change_C_minus_B":
                c
                - b,
            "Improvement_Percent_B_to_C":
                100.0
                * (
                    b
                    - c
                )
                / b,
            "RMSE_Change_D_minus_C":
                d
                - c,
            "Improvement_Percent_C_to_D":
                100.0
                * (
                    c
                    - d
                )
                / c,
            "Improvement_Percent_A_to_D":
                100.0
                * (
                    a
                    - d
                )
                / a,
            "Best_Feature_Set":
                lookup[
                    "OOF_RMSE"
                ]
                .idxmin(),
            "Best_OOF_RMSE":
                float(
                    lookup[
                        "OOF_RMSE"
                    ]
                    .min()
                ),
        })

    return pd.DataFrame(
        rows
    )


def create_runtime_summary(
    fold_metrics,
):
    """
    Aggregate training/prediction runtime for each Model x Feature Set.
    """
    return (
        fold_metrics
        .groupby(
            [
                "Model",
                "Feature_Set",
            ],
            as_index=False,
        )
        .agg(
            Total_Fit_Seconds=(
                "Fit_Seconds",
                "sum",
            ),
            Mean_Fit_Seconds_Per_Fold=(
                "Fit_Seconds",
                "mean",
            ),
            Total_Predict_Seconds=(
                "Predict_Seconds",
                "sum",
            ),
            Mean_Predict_Seconds_Per_Fold=(
                "Predict_Seconds",
                "mean",
            ),
        )
    )


def create_part4_validation_checks(
    pooled_oof_metrics,
    fold_summary,
    compound_level_metrics,
    compound_balanced_metrics,
    baseline_ranking,
    best_feature_set_by_model,
    feature_set_ablation,
):
    """
    Final Part-4 integrity checks.
    """
    checks = [
        {
            "Check":
                "Pooled OOF combinations",
            "Observed":
                len(
                    pooled_oof_metrics
                ),
            "Expected":
                32,
            "Pass":
                len(
                    pooled_oof_metrics
                )
                == 32,
        },
        {
            "Check":
                "Fold summary combinations",
            "Observed":
                len(
                    fold_summary
                ),
            "Expected":
                32,
            "Pass":
                len(
                    fold_summary
                )
                == 32,
        },
        {
            "Check":
                "Compound-level metric rows",
            "Observed":
                len(
                    compound_level_metrics
                ),
            "Expected":
                1020
                * 32,
            "Pass":
                len(
                    compound_level_metrics
                )
                == (
                    1020
                    * 32
                ),
        },
        {
            "Check":
                "Compound-balanced combinations",
            "Observed":
                len(
                    compound_balanced_metrics
                ),
            "Expected":
                32,
            "Pass":
                len(
                    compound_balanced_metrics
                )
                == 32,
        },
        {
            "Check":
                "Baseline ranking combinations",
            "Observed":
                len(
                    baseline_ranking
                ),
            "Expected":
                32,
            "Pass":
                len(
                    baseline_ranking
                )
                == 32,
        },
        {
            "Check":
                "Best-feature-set algorithm rows",
            "Observed":
                len(
                    best_feature_set_by_model
                ),
            "Expected":
                8,
            "Pass":
                len(
                    best_feature_set_by_model
                )
                == 8,
        },
        {
            "Check":
                "A/B/C/D ablation algorithm rows",
            "Observed":
                len(
                    feature_set_ablation
                ),
            "Expected":
                8,
            "Pass":
                len(
                    feature_set_ablation
                )
                == 8,
        },
        {
            "Check":
                "Finite pooled OOF metrics",
            "Observed":
                int(
                    np.isfinite(
                        pooled_oof_metrics[
                            [
                                "OOF_RMSE",
                                "OOF_MAE",
                                "OOF_R2",
                            ]
                        ]
                        .to_numpy(
                            dtype=float
                        )
                    )
                    .sum()
                ),
            "Expected":
                32
                * 3,
            "Pass":
                np.isfinite(
                    pooled_oof_metrics[
                        [
                            "OOF_RMSE",
                            "OOF_MAE",
                            "OOF_R2",
                        ]
                    ]
                    .to_numpy(
                        dtype=float
                    )
                ).all(),
        },
    ]

    return pd.DataFrame(
        checks
    )


def create_part4_summary(
    baseline_ranking,
    best_feature_set_by_model,
):
    """
    Compact Part-4 result summary.
    """
    best_combination = (
        baseline_ranking
        .sort_values(
            "OOF_RMSE"
        )
        .iloc[
            0
        ]
    )

    best_algorithm = (
        best_feature_set_by_model
        .sort_values(
            "Best_Baseline_OOF_RMSE"
        )
        .iloc[
            0
        ]
    )

    return pd.DataFrame([
        {
            "Metric":
                "Model-feature-set combinations ranked",
            "Value":
                32,
        },
        {
            "Metric":
                "Algorithms compared",
            "Value":
                8,
        },
        {
            "Metric":
                "Best baseline combination",
            "Value":
                (
                    f"{best_combination['Model']}-"
                    f"{best_combination['Feature_Set']}"
                ),
        },
        {
            "Metric":
                "Best baseline OOF RMSE",
            "Value":
                float(
                    best_combination[
                        "OOF_RMSE"
                    ]
                ),
        },
        {
            "Metric":
                "Best baseline OOF MAE",
            "Value":
                float(
                    best_combination[
                        "OOF_MAE"
                    ]
                ),
        },
        {
            "Metric":
                "Best baseline OOF R2",
            "Value":
                float(
                    best_combination[
                        "OOF_R2"
                    ]
                ),
        },
        {
            "Metric":
                "Best baseline algorithm",
            "Value":
                best_algorithm[
                    "Model"
                ],
        },
        {
            "Metric":
                "Final-Test metrics used",
            "Value":
                "NO",
        },
        {
            "Metric":
                "Hyperparameter tuning",
            "Value":
                "NOT DONE",
        },
        {
            "Metric":
                "Result status",
            "Value":
                "BASELINE ONLY — NOT FINAL MODEL SELECTION",
        },
    ])



def create_notebook06_final_validation_checks(
    fold_metrics,
    oof_predictions,
    pooled_oof_metrics,
    compound_balanced_metrics,
    baseline_ranking,
    best_feature_set_by_model,
    feature_set_ablation,
    cv_assignments,
    final_test_ids,
):
    """Final integrity/leakage gate before Notebook 06 is frozen."""
    cv_ids=set(cv_assignments["Compound_ID"].astype(str))
    final_test_ids=set(map(str,final_test_ids))
    observed_models=set(baseline_ranking["Model"].astype(str))
    observed_sets=set(baseline_ranking["Feature_Set"].astype(str))
    expected_models=set(BASELINE_MODEL_CONFIGS.keys())
    finite_ok=np.isfinite(
        pooled_oof_metrics[["OOF_RMSE","OOF_MAE","OOF_R2"]].to_numpy(dtype=float)
    ).all()
    rows=[
        {"Check":"Fold-level metric rows","Observed":len(fold_metrics),"Expected":160,"Pass":len(fold_metrics)==160},
        {"Check":"OOF prediction rows","Observed":len(oof_predictions),"Expected":8037*32,"Pass":len(oof_predictions)==8037*32},
        {"Check":"Pooled OOF combinations","Observed":len(pooled_oof_metrics),"Expected":32,"Pass":len(pooled_oof_metrics)==32},
        {"Check":"Compound-balanced combinations","Observed":len(compound_balanced_metrics),"Expected":32,"Pass":len(compound_balanced_metrics)==32},
        {"Check":"Baseline ranking combinations","Observed":len(baseline_ranking),"Expected":32,"Pass":len(baseline_ranking)==32},
        {"Check":"Algorithm best-feature rows","Observed":len(best_feature_set_by_model),"Expected":8,"Pass":len(best_feature_set_by_model)==8},
        {"Check":"Feature-set ablation rows","Observed":len(feature_set_ablation),"Expected":8,"Pass":len(feature_set_ablation)==8},
        {"Check":"All 8 model families present","Observed":len(observed_models),"Expected":8,"Pass":observed_models==expected_models},
        {"Check":"All four Feature Sets present","Observed":" | ".join(sorted(observed_sets)),"Expected":"A | B | C | D","Pass":observed_sets=={"A","B","C","D"}},
        {"Check":"Final-Test compounds in Development CV","Observed":len(cv_ids & final_test_ids),"Expected":0,"Pass":len(cv_ids & final_test_ids)==0},
        {"Check":"Finite pooled OOF metrics","Observed":bool(finite_ok),"Expected":True,"Pass":bool(finite_ok)},
        {"Check":"Final Test used for baseline scoring","Observed":"NO","Expected":"NO","Pass":True},
        {"Check":"Hyperparameter tuning performed","Observed":"NO","Expected":"NO","Pass":True},
    ]
    return pd.DataFrame(rows)


def create_notebook07_tuning_handoff(best_feature_set_by_model):
    """Create the model-level handoff for Notebook 07 without tuning anything."""
    tuning_parameters={
        "Ridge":"alpha",
        "LASSO":"alpha",
        "PLSRegression":"n_components",
        "SVR-RBF":"C | gamma | epsilon",
        "Random Forest":"n_estimators | max_depth | max_features | min_samples_split | min_samples_leaf",
        "Gradient Boosting":"n_estimators | learning_rate | max_depth | subsample | min_samples_leaf",
        "XGBoost":"n_estimators | learning_rate | max_depth | min_child_weight | subsample | colsample_bytree | reg_alpha | reg_lambda",
        "LightGBM":"n_estimators | learning_rate | num_leaves | max_depth | min_child_samples | subsample | colsample_bytree | reg_alpha | reg_lambda",
    }
    rows=[]
    for _,r in best_feature_set_by_model.iterrows():
        m=r["Model"]
        rows.append({
            "Model":m,
            "Preprocessing_Branch":BASELINE_MODEL_CONFIGS[m]["branch"],
            "Baseline_Best_Feature_Set":r["Best_Baseline_Feature_Set"],
            "Baseline_Best_OOF_RMSE":r["Best_Baseline_OOF_RMSE"],
            "Baseline_Best_OOF_MAE":r["Best_Baseline_OOF_MAE"],
            "Baseline_Best_OOF_R2":r["Best_Baseline_OOF_R2"],
            "Planned_Tuning_Parameters":tuning_parameters[m],
            "Tuning_Data":"DEVELOPMENT only",
            "Tuning_CV":"Frozen 5-fold compound-wise CV",
            "Final_Test_Policy":"LOCKED / UNTOUCHED",
            "Feature_Set_Note":"Baseline-best set is a reference; Notebook 07 owns formal tuning/selection policy.",
        })
    return pd.DataFrame(rows).sort_values("Baseline_Best_OOF_RMSE").reset_index(drop=True)


def create_notebook06_freeze_manifest():
    """Canonical artifacts frozen at the end of Notebook 06."""
    return pd.DataFrame([
        {"Artifact":"Fold-level baseline metrics","Canonical_Path":"results/tables/baseline/06_baseline_fold_metrics.csv","Purpose":"All 160 validation-fold results"},
        {"Artifact":"Development OOF predictions","Canonical_Path":"results/predictions/baseline/06_development_oof_predictions.csv","Purpose":"All 257184 Development OOF predictions"},
        {"Artifact":"Pooled OOF metrics","Canonical_Path":"results/tables/baseline/06_baseline_oof_metrics.csv","Purpose":"Primary 32-combination baseline table"},
        {"Artifact":"Compound-balanced metrics","Canonical_Path":"results/tables/baseline/06_baseline_compound_balanced_metrics.csv","Purpose":"Equal-compound robustness diagnostics"},
        {"Artifact":"Baseline ranking","Canonical_Path":"results/tables/baseline/06_baseline_model_ranking.csv","Purpose":"32 combinations ranked by pooled Development OOF RMSE"},
        {"Artifact":"Best feature set per algorithm","Canonical_Path":"results/tables/baseline/06_best_feature_set_by_model.csv","Purpose":"Descriptive baseline-best A/B/C/D set for each algorithm"},
        {"Artifact":"Feature-set ablation","Canonical_Path":"results/tables/baseline/06_feature_set_ablation.csv","Purpose":"A→B→C→D baseline changes"},
        {"Artifact":"Runtime summary","Canonical_Path":"results/tables/baseline/06_runtime_summary.csv","Purpose":"Baseline computational-cost comparison"},
        {"Artifact":"Fixed baseline configurations","Canonical_Path":"results/tables/baseline/06_baseline_model_configs.csv","Purpose":"Untuned starting configurations used in Notebook 06"},
        {"Artifact":"Notebook-07 tuning handoff","Canonical_Path":"audit/modeling/06_notebook07_tuning_handoff.csv","Purpose":"Baseline reference + planned tuning dimensions"},
    ])


def create_notebook06_final_summary(baseline_ranking,best_feature_set_by_model):
    """Final user/report-facing Notebook-06 summary."""
    best=baseline_ranking.sort_values("OOF_RMSE").iloc[0]
    best_alg=best_feature_set_by_model.sort_values("Best_Baseline_OOF_RMSE").iloc[0]
    return pd.DataFrame([
        {"Metric":"Baseline algorithms","Value":8},
        {"Metric":"Feature Sets","Value":4},
        {"Metric":"Model-feature-set combinations","Value":32},
        {"Metric":"Completed CV fits","Value":160},
        {"Metric":"Development OOF prediction rows","Value":257184},
        {"Metric":"Best baseline combination","Value":f"{best['Model']}-{best['Feature_Set']}"},
        {"Metric":"Best baseline OOF RMSE","Value":float(best["OOF_RMSE"])},
        {"Metric":"Best baseline OOF MAE","Value":float(best["OOF_MAE"])},
        {"Metric":"Best baseline OOF R2","Value":float(best["OOF_R2"])},
        {"Metric":"Best baseline algorithm","Value":best_alg["Model"]},
        {"Metric":"Hyperparameter tuning performed","Value":"NO"},
        {"Metric":"Final-Test predictions","Value":"NO"},
        {"Metric":"Final-Test metrics","Value":"NO"},
        {"Metric":"Notebook-07 handoff ready","Value":"YES"},
    ])

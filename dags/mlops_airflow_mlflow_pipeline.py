"""
MLOps Pipeline: Apache Airflow + MLflow
Titanic Survival Prediction
Author: MLOps Assignment
"""

import os
import logging
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.dummy import DummyOperator
from airflow.utils.dates import days_ago

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────────────
# CONFIGURATION — change hyperparams here per run
# ─────────────────────────────────────────────────
MODEL_TYPE = "LogisticRegression"        # "LogisticRegression" or "RandomForest"
N_ESTIMATORS = 50                # RandomForest: 50 | 100 | 200
MAX_DEPTH = 3                     # RandomForest: 3 | 5 | 10
C_PARAM = 1.0                      # LogisticRegression: 0.1 | 1.0 | 10.0
MAX_ITER = 200                     # LogisticRegression max iterations
ACCURACY_THRESHOLD = 0.80          # Branch threshold
DATASET_PATH = "/home/hasan/mlops_project/data/Titanic-Dataset.csv"
MLFLOW_TRACKING_URI = "sqlite:////home/hasan/mlops_project/mlruns/mlflow.db"
EXPERIMENT_NAME = "Titanic_Survival_Prediction"

# ─────────────────────────────────────────────────
# DEFAULT ARGS
# ─────────────────────────────────────────────────
default_args = {
    "owner": "mlops_student",
    "depends_on_past": False,
    "start_date": days_ago(1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,                        # Task 3: retry demonstration
    "retry_delay": timedelta(seconds=10),
}

# ─────────────────────────────────────────────────
# TASK 2 — DATA INGESTION
# ─────────────────────────────────────────────────
def data_ingestion(**kwargs):
    """Load Titanic CSV, print shape, log missing values, push path via XCom."""
    logging.info("=== TASK 2: DATA INGESTION ===")

    # Reset retry flag so each fresh DAG run re-demonstrates the failure+retry
    if os.path.exists(RETRY_FLAG_FILE):
        os.remove(RETRY_FLAG_FILE)
        logging.info("Retry flag reset — data_validation will demonstrate failure+retry.")

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}. "
                                f"Please place Titanic-Dataset.csv in /home/hasan/mlops_project/data/")

    df = pd.read_csv(DATASET_PATH)

    # Print shape
    logging.info(f"Dataset Shape: {df.shape}")
    print(f"[DATA INGESTION] Dataset Shape: {df.shape}")
    print(f"[DATA INGESTION] Columns: {list(df.columns)}")

    # Log missing values
    missing = df.isnull().sum()
    logging.info(f"Missing Values:\n{missing[missing > 0]}")
    print(f"[DATA INGESTION] Missing Values:\n{missing[missing > 0]}")

    # Push path via XCom
    kwargs["ti"].xcom_push(key="dataset_path", value=DATASET_PATH)
    kwargs["ti"].xcom_push(key="dataset_shape", value=str(df.shape))
    logging.info(f"Dataset path pushed to XCom: {DATASET_PATH}")
    return DATASET_PATH


# ─────────────────────────────────────────────────
# TASK 3 — DATA VALIDATION (with intentional retry)
# ─────────────────────────────────────────────────
RETRY_FLAG_FILE = "/tmp/airflow_validation_attempted.flag"

def data_validation(**kwargs):
    """
    Check missing % in Age and Embarked.
    Raise exception if missing > 30%.
    Intentional failure on first attempt for retry demonstration.
    Uses a flag file so the counter works correctly across Airflow retries.
    """
    logging.info("=== TASK 3: DATA VALIDATION ===")

    dataset_path = kwargs["ti"].xcom_pull(key="dataset_path", task_ids="data_ingestion")
    df = pd.read_csv(dataset_path)

    # ── Intentional failure on FIRST attempt only (retry demo) ─────────────
    # Uses a flag file: if file does NOT exist → first attempt → fail and create flag
    # On retry: file exists → skip the intentional failure → continue normally
    if not os.path.exists(RETRY_FLAG_FILE):
        # Create the flag so next attempt (retry) skips this block
        open(RETRY_FLAG_FILE, "w").close()
        logging.warning("INTENTIONAL FAILURE on attempt 1 — demonstrating retry behavior!")
        logging.warning("Airflow will retry this task automatically in 10 seconds.")
        raise RuntimeError("Simulated validation failure (attempt 1) — Airflow will retry.")

    logging.info("Attempt 2 (retry) — skipping intentional failure, running real validation.")

    # ── Real validation ─────────────────────────────────────────────────────
    age_missing_pct = (df["Age"].isnull().sum() / len(df)) * 100
    embarked_missing_pct = (df["Embarked"].isnull().sum() / len(df)) * 100

    logging.info(f"Age missing: {age_missing_pct:.2f}%")
    logging.info(f"Embarked missing: {embarked_missing_pct:.2f}%")
    print(f"[VALIDATION] Age missing: {age_missing_pct:.2f}%")
    print(f"[VALIDATION] Embarked missing: {embarked_missing_pct:.2f}%")

    if age_missing_pct > 30:
        raise ValueError(f"Age column missing {age_missing_pct:.1f}% — exceeds 30% threshold!")
    if embarked_missing_pct > 30:
        raise ValueError(f"Embarked column missing {embarked_missing_pct:.1f}% — exceeds 30%!")

    logging.info("Validation PASSED — missing values within acceptable range.")
    return "validation_passed"


# ─────────────────────────────────────────────────
# TASK 4a — HANDLE MISSING VALUES (parallel)
# ─────────────────────────────────────────────────
def handle_missing_values(**kwargs):
    """Fill Age with median, Embarked with mode. Save cleaned file."""
    logging.info("=== TASK 4a: HANDLE MISSING VALUES ===")

    dataset_path = kwargs["ti"].xcom_pull(key="dataset_path", task_ids="data_ingestion")
    df = pd.read_csv(dataset_path)

    # Fill Age with median
    age_median = df["Age"].median()
    df["Age"].fillna(age_median, inplace=True)
    logging.info(f"Filled Age NaN with median: {age_median:.2f}")

    # Fill Embarked with mode
    embarked_mode = df["Embarked"].mode()[0]
    df["Embarked"].fillna(embarked_mode, inplace=True)
    logging.info(f"Filled Embarked NaN with mode: {embarked_mode}")

    # Save intermediate file
    cleaned_path = "/home/hasan/mlops_project/data/titanic_missing_handled.csv"
    df.to_csv(cleaned_path, index=False)
    logging.info(f"Saved: {cleaned_path}")

    kwargs["ti"].xcom_push(key="missing_handled_path", value=cleaned_path)
    return cleaned_path


# ─────────────────────────────────────────────────
# TASK 4b — FEATURE ENGINEERING (parallel)
# ─────────────────────────────────────────────────
def feature_engineering(**kwargs):
    """Create FamilySize and IsAlone features. Save result."""
    logging.info("=== TASK 4b: FEATURE ENGINEERING ===")

    dataset_path = kwargs["ti"].xcom_pull(key="dataset_path", task_ids="data_ingestion")
    df = pd.read_csv(dataset_path)

    # Feature engineering
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    logging.info(f"FamilySize stats:\n{df['FamilySize'].describe()}")
    logging.info(f"IsAlone distribution:\n{df['IsAlone'].value_counts()}")
    print(f"[FEATURE ENG] FamilySize range: {df['FamilySize'].min()} - {df['FamilySize'].max()}")
    print(f"[FEATURE ENG] IsAlone passengers: {df['IsAlone'].sum()}")

    # Save
    feat_path = "/home/hasan/mlops_project/data/titanic_features.csv"
    df.to_csv(feat_path, index=False)
    kwargs["ti"].xcom_push(key="features_path", value=feat_path)
    return feat_path


# ─────────────────────────────────────────────────
# TASK 5 — DATA ENCODING
# ─────────────────────────────────────────────────
def data_encoding(**kwargs):
    """Encode Sex, Embarked. Drop irrelevant columns. Merge parallel outputs."""
    logging.info("=== TASK 5: DATA ENCODING ===")

    # Pull paths from both parallel tasks
    missing_path = kwargs["ti"].xcom_pull(key="missing_handled_path", task_ids="handle_missing_values")
    feat_path    = kwargs["ti"].xcom_pull(key="features_path", task_ids="feature_engineering")

    # Read both outputs
    df_missing = pd.read_csv(missing_path)   # has Age/Embarked filled
    df_feat    = pd.read_csv(feat_path)       # has FamilySize, IsAlone

    # Start fresh from the original dataset path and rebuild cleanly
    # to avoid any index/order mismatch between parallel tasks
    dataset_path = kwargs["ti"].xcom_pull(key="dataset_path", task_ids="data_ingestion")
    df = pd.read_csv(dataset_path)

    # Apply missing value fixes (from task 4a)
    df["Age"].fillna(df_missing["Age"].median(), inplace=True)
    embarked_mode = df["Embarked"].mode()[0]
    df["Embarked"].fillna(embarked_mode, inplace=True)

    # Apply feature engineering (from task 4b)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"]    = (df["FamilySize"] == 1).astype(int)

    # Drop irrelevant columns BEFORE encoding
    drop_cols = ["Name", "Ticket", "Cabin", "PassengerId"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Encode Sex: female=0, male=1
    le = LabelEncoder()
    df["Sex"] = le.fit_transform(df["Sex"])
    logging.info(f"Sex encoded: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # Encode Embarked: C=0, Q=1, S=2
    df["Embarked"] = le.fit_transform(df["Embarked"].astype(str))
    logging.info("Embarked encoded.")

    # Drop any remaining rows with NaN (safety net)
    before = len(df)
    df.dropna(inplace=True)
    after = len(df)
    if before != after:
        logging.warning(f"Dropped {before - after} rows with remaining NaN values.")

    logging.info(f"Final columns: {list(df.columns)}")
    logging.info(f"Final shape: {df.shape}")
    print(f"[ENCODING] Final dataset shape: {df.shape}")
    print(f"[ENCODING] Columns: {list(df.columns)}")

    # Save encoded dataset
    encoded_path = "/home/hasan/mlops_project/data/titanic_encoded.csv"
    df.to_csv(encoded_path, index=False)
    kwargs["ti"].xcom_push(key="encoded_path", value=encoded_path)
    return encoded_path


# ─────────────────────────────────────────────────
# TASK 6 — MODEL TRAINING WITH MLFLOW
# ─────────────────────────────────────────────────
def model_training(**kwargs):
    """Train model, log hyperparams and artifacts to MLflow."""
    logging.info("=== TASK 6: MODEL TRAINING ===")

    encoded_path = kwargs["ti"].xcom_pull(key="encoded_path", task_ids="data_encoding")
    df = pd.read_csv(encoded_path)

    X = df.drop("Survived", axis=1)
    y = df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    logging.info(f"Train size: {X_train.shape}, Test size: {X_test.shape}")

    # MLflow setup
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"{MODEL_TYPE}_{datetime.now().strftime('%Y%m%d_%H%M%S')}") as run:
        run_id = run.info.run_id
        logging.info(f"MLflow Run ID: {run_id}")

        # Log model type and hyperparameters
        mlflow.log_param("model_type", MODEL_TYPE)
        mlflow.log_param("dataset_size", len(df))
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))

        # Train chosen model
        if MODEL_TYPE == "RandomForest":
            mlflow.log_param("n_estimators", N_ESTIMATORS)
            mlflow.log_param("max_depth", MAX_DEPTH)
            model = RandomForestClassifier(
                n_estimators=N_ESTIMATORS,
                max_depth=MAX_DEPTH,
                random_state=42
            )
        else:  # LogisticRegression
            mlflow.log_param("C", C_PARAM)
            mlflow.log_param("max_iter", MAX_ITER)
            model = LogisticRegression(C=C_PARAM, max_iter=MAX_ITER, random_state=42)

        model.fit(X_train, y_train)
        logging.info(f"Model trained: {MODEL_TYPE}")

        # Log model artifact
        mlflow.sklearn.log_model(model, "model")
        logging.info("Model artifact logged to MLflow.")

        # Save test data for evaluation task
        X_test.to_csv("/home/hasan/mlops_project/data/X_test.csv", index=False)
        y_test.to_csv("/home/hasan/mlops_project/data/y_test.csv", index=False)

        # Push run_id and model info to XCom
        kwargs["ti"].xcom_push(key="mlflow_run_id", value=run_id)
        kwargs["ti"].xcom_push(key="model_type", value=MODEL_TYPE)

        import joblib
        model_path = "/home/hasan/mlops_project/data/trained_model.pkl"
        joblib.dump(model, model_path)
        kwargs["ti"].xcom_push(key="model_path", value=model_path)

    logging.info(f"Training complete. Run ID: {run_id}")
    return run_id


# ─────────────────────────────────────────────────
# TASK 7 — MODEL EVALUATION
# ─────────────────────────────────────────────────
def model_evaluation(**kwargs):
    """Compute metrics, log to MLflow, push accuracy via XCom."""
    logging.info("=== TASK 7: MODEL EVALUATION ===")

    import joblib
    run_id = kwargs["ti"].xcom_pull(key="mlflow_run_id", task_ids="model_training")
    model_path = kwargs["ti"].xcom_pull(key="model_path", task_ids="model_training")

    model = joblib.load(model_path)
    X_test = pd.read_csv("/home/hasan/mlops_project/data/X_test.csv")
    y_test = pd.read_csv("/home/hasan/mlops_project/data/y_test.csv").squeeze()

    y_pred = model.predict(X_test)

    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)

    logging.info(f"Accuracy:  {accuracy:.4f}")
    logging.info(f"Precision: {precision:.4f}")
    logging.info(f"Recall:    {recall:.4f}")
    logging.info(f"F1-Score:  {f1:.4f}")
    print(f"[EVALUATION] Accuracy={accuracy:.4f} | Precision={precision:.4f} | Recall={recall:.4f} | F1={f1:.4f}")

    # Log metrics to MLflow (resume existing run)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
    logging.info("Metrics logged to MLflow.")

    # Push accuracy for branching
    kwargs["ti"].xcom_push(key="accuracy", value=accuracy)
    return accuracy


# ─────────────────────────────────────────────────
# TASK 8 — BRANCHING LOGIC
# ─────────────────────────────────────────────────
def branch_on_accuracy(**kwargs):
    """Route to register_model or reject_model based on accuracy threshold."""
    accuracy = kwargs["ti"].xcom_pull(key="accuracy", task_ids="model_evaluation")
    logging.info(f"[BRANCH] Accuracy={accuracy:.4f}, Threshold={ACCURACY_THRESHOLD}")
    if accuracy >= ACCURACY_THRESHOLD:
        logging.info("[BRANCH] → REGISTER MODEL")
        return "register_model"
    else:
        logging.info("[BRANCH] → REJECT MODEL")
        return "reject_model"


# ─────────────────────────────────────────────────
# TASK 9a — MODEL REGISTRATION
# ─────────────────────────────────────────────────
def register_model(**kwargs):
    """Register approved model in MLflow Model Registry."""
    logging.info("=== TASK 9a: MODEL REGISTRATION ===")

    run_id    = kwargs["ti"].xcom_pull(key="mlflow_run_id", task_ids="model_training")
    accuracy  = kwargs["ti"].xcom_pull(key="accuracy", task_ids="model_evaluation")
    model_type = kwargs["ti"].xcom_pull(key="model_type", task_ids="model_training")

    model_name = f"Titanic_{model_type}_Model"
    model_uri  = f"runs:/{run_id}/model"

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    result = mlflow.register_model(model_uri=model_uri, name=model_name)
    logging.info(f"Model registered: {model_name} (version {result.version})")
    print(f"[REGISTER] Model '{model_name}' v{result.version} registered! Accuracy={accuracy:.4f}")

    # Tag the registered model version
    from mlflow import MlflowClient
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    client.set_model_version_tag(
        name=model_name,
        version=result.version,
        key="accuracy",
        value=str(round(accuracy, 4))
    )
    client.set_model_version_tag(
        name=model_name,
        version=result.version,
        key="status",
        value="approved"
    )
    logging.info("Model tags set in registry.")
    return f"Registered: {model_name} v{result.version}"


# ─────────────────────────────────────────────────
# TASK 9b — MODEL REJECTION
# ─────────────────────────────────────────────────
def reject_model(**kwargs):
    """Log rejection reason when accuracy below threshold."""
    logging.info("=== TASK 9b: MODEL REJECTED ===")

    run_id   = kwargs["ti"].xcom_pull(key="mlflow_run_id", task_ids="model_training")
    accuracy = kwargs["ti"].xcom_pull(key="accuracy", task_ids="model_evaluation")

    reason = (f"Model rejected: accuracy={accuracy:.4f} is below threshold "
              f"{ACCURACY_THRESHOLD}. Requires retraining.")
    logging.warning(reason)
    print(f"[REJECT] {reason}")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("rejection_reason", reason)
        mlflow.set_tag("model_status", "rejected")

    return reason


# ─────────────────────────────────────────────────
# DAG DEFINITION
# ─────────────────────────────────────────────────
with DAG(
    dag_id="mlops_airflow_mlflow_pipeline",
    default_args=default_args,
    description="End-to-end MLOps pipeline: Titanic survival prediction",
    schedule_interval=None,        # Trigger manually
    catchup=False,
    tags=["mlops", "titanic", "mlflow"],
) as dag:

    # ── Start marker ──────────────────────────────
    start = DummyOperator(task_id="start")

    # ── Task 2: Data Ingestion ─────────────────────
    t_ingest = PythonOperator(
        task_id="data_ingestion",
        python_callable=data_ingestion,
    )

    # ── Task 3: Data Validation (retries on failure) ─
    t_validate = PythonOperator(
        task_id="data_validation",
        python_callable=data_validation,
        retries=2,
        retry_delay=timedelta(seconds=10),
    )

    # ── Task 4a & 4b: Parallel Processing ──────────
    t_missing = PythonOperator(
        task_id="handle_missing_values",
        python_callable=handle_missing_values,
    )

    t_features = PythonOperator(
        task_id="feature_engineering",
        python_callable=feature_engineering,
    )

    # ── Task 5: Encoding ───────────────────────────
    t_encode = PythonOperator(
        task_id="data_encoding",
        python_callable=data_encoding,
    )

    # ── Task 6: Model Training ─────────────────────
    t_train = PythonOperator(
        task_id="model_training",
        python_callable=model_training,
    )

    # ── Task 7: Model Evaluation ───────────────────
    t_eval = PythonOperator(
        task_id="model_evaluation",
        python_callable=model_evaluation,
    )

    # ── Task 8: Branching ──────────────────────────
    t_branch = BranchPythonOperator(
        task_id="branch_on_accuracy",
        python_callable=branch_on_accuracy,
    )

    # ── Task 9a: Register ──────────────────────────
    t_register = PythonOperator(
        task_id="register_model",
        python_callable=register_model,
    )

    # ── Task 9b: Reject ────────────────────────────
    t_reject = PythonOperator(
        task_id="reject_model",
        python_callable=reject_model,
    )

    # ── End marker ─────────────────────────────────
    end = DummyOperator(
        task_id="end",
        trigger_rule="none_failed_min_one_success",
    )

    # ─────────────────────────────────────────────────
    # DEPENDENCY GRAPH (no cyclic dependencies)
    #
    # start
    #   └─► data_ingestion
    #         └─► data_validation
    #               ├─► handle_missing_values ─┐
    #               └─► feature_engineering   ─┤
    #                                          └─► data_encoding
    #                                                └─► model_training
    #                                                      └─► model_evaluation
    #                                                            └─► branch_on_accuracy
    #                                                                  ├─► register_model ─┐
    #                                                                  └─► reject_model   ─┤
    #                                                                                      └─► end
    # ─────────────────────────────────────────────────

    start >> t_ingest >> t_validate
    t_validate >> [t_missing, t_features]          # PARALLEL tasks
    [t_missing, t_features] >> t_encode
    t_encode >> t_train >> t_eval >> t_branch
    t_branch >> [t_register, t_reject]
    [t_register, t_reject] >> end

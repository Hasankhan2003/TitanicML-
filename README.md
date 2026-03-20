# MLOps Pipeline: Apache Airflow + MLflow
### Titanic Survival Prediction — End-to-End Machine Learning Pipeline

**Student ID:** i221945  
**Assignment:** MLOps Pipeline with Airflow DAG and MLflow Experiment Tracking  
**Dataset:** [Titanic Dataset — Kaggle](https://www.kaggle.com/datasets/yasserh/titanic-dataset/data)

---

## Overview

This project implements a complete end-to-end MLOps pipeline that:
- Uses **Apache Airflow** to orchestrate a 12-task DAG with parallel execution and branching logic
- Uses **MLflow** to track experiments, log metrics/parameters, and register approved models
- Trains and evaluates **Random Forest** and **Logistic Regression** models on the Titanic dataset
- Automatically registers models with accuracy ≥ 0.80 and rejects models below the threshold

---

## Project Structure

```
mlops_project/
├── dags/
│   └── mlops_airflow_mlflow_pipeline.py   # Main Airflow DAG file
├── data/
│   └── Titanic-Dataset.csv                # Titanic dataset (place here)
├── mlruns/
│   └── mlflow.db                          # MLflow SQLite backend (auto-created)
├── airflow_home/                          # Airflow config and logs (auto-created)
├── mlops_env/                             # Python virtual environment
├── requirements.txt
├── start_mlflow.sh                        # Helper script to start MLflow
└── README.md
```

---

## Requirements

- Ubuntu 20.04 or later
- Python 3.10 or higher
- Git

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/mlops-airflow-mlflow.git
cd mlops-airflow-mlflow
```

### 2. Create and activate virtual environment
```bash
python3 -m venv mlops_env
source mlops_env/bin/activate
```

### 3. Install Apache Airflow
```bash
AIRFLOW_VERSION=2.8.1
PYTHON_VERSION="3.10"
CONSTRAINT_URL="https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PYTHON_VERSION}.txt"

pip install "apache-airflow==${AIRFLOW_VERSION}" --constraint "${CONSTRAINT_URL}"
```

### 4. Install remaining dependencies
```bash
pip install mlflow==2.10.2 scikit-learn==1.4.0 pandas==2.1.4 numpy==1.26.3 joblib==1.3.2
```

### 5. Download the Titanic dataset
Download from [Kaggle](https://www.kaggle.com/datasets/yasserh/titanic-dataset/data) and place it at:
```
data/Titanic-Dataset.csv
```

### 6. Initialize Airflow
```bash
export AIRFLOW_HOME=~/mlops_project/airflow_home
airflow db init
```

### 7. Create Airflow admin user
```bash
airflow users create \
    --username admin \
    --firstname MLOps \
    --lastname Student \
    --role Admin \
    --email admin@mlops.local \
    --password admin123
```

### 8. Configure Airflow DAGs folder
Edit `~/mlops_project/airflow_home/airflow.cfg`:
```
dags_folder = /home/YOUR_USERNAME/mlops_project/dags
load_examples = False
```

### 9. Update dataset path in DAG file
Open `dags/mlops_airflow_mlflow_pipeline.py` and update line 35:
```python
DATASET_PATH = "/home/YOUR_USERNAME/mlops_project/data/Titanic-Dataset.csv"
```
Replace all `/home/hasan/` paths with your actual username.

---

## Running the Pipeline

You need **3 terminals** open simultaneously.

### Terminal 1 — Start MLflow Server
```bash
cd ~/mlops_project
source mlops_env/bin/activate
mlflow server \
    --host 0.0.0.0 \
    --port 5000 \
    --backend-store-uri sqlite:////home/YOUR_USERNAME/mlops_project/mlruns/mlflow.db \
    --default-artifact-root /home/YOUR_USERNAME/mlops_project/mlruns
```
MLflow UI: **http://localhost:5000**

### Terminal 2 — Start Airflow Scheduler
```bash
cd ~/mlops_project
source mlops_env/bin/activate
export AIRFLOW_HOME=~/mlops_project/airflow_home
airflow scheduler
```

### Terminal 3 — Start Airflow Webserver
```bash
cd ~/mlops_project
source mlops_env/bin/activate
export AIRFLOW_HOME=~/mlops_project/airflow_home
airflow webserver --port 8080
```
Airflow UI: **http://localhost:8080** (login: admin / admin123)

### Terminal 4 — Trigger the DAG
```bash
cd ~/mlops_project
source mlops_env/bin/activate
export AIRFLOW_HOME=~/mlops_project/airflow_home
airflow dags trigger mlops_airflow_mlflow_pipeline
```

---

## Running Multiple Experiments

Edit the configuration constants at the top of `dags/mlops_airflow_mlflow_pipeline.py` before each run.

**Experiment 1 — Strong Random Forest (registers):**
```python
MODEL_TYPE = "RandomForest"
N_ESTIMATORS = 200
MAX_DEPTH = 10
```

**Experiment 2 — Weak Random Forest (rejects):**
```python
MODEL_TYPE = "RandomForest"
N_ESTIMATORS = 50
MAX_DEPTH = 3
```

**Experiment 3 — Logistic Regression (registers):**
```python
MODEL_TYPE = "LogisticRegression"
C_PARAM = 1.0
MAX_ITER = 200
```

After each edit, reset the retry flag and trigger:
```bash
rm -f /tmp/airflow_validation_attempted.flag
airflow dags trigger mlops_airflow_mlflow_pipeline
```

---

## DAG Structure

```
start
  └─► data_ingestion          (Task 2) Load CSV, log shape, push path via XCom
        └─► data_validation   (Task 3) Validate missing %, retry on first attempt
              ├─► handle_missing_values   (Task 4a) ─┐  PARALLEL
              └─► feature_engineering     (Task 4b) ─┤
                                                     └─► data_encoding    (Task 5)
                                                           └─► model_training   (Task 6)
                                                                 └─► model_evaluation  (Task 7)
                                                                       └─► branch_on_accuracy (Task 8)
                                                                             ├─► register_model (Task 9a)
                                                                             └─► reject_model   (Task 9b)
                                                                                   └─► end
```

**Key design decisions:**
- No cyclic dependencies — data flows in one direction only
- Tasks 4a and 4b run in **parallel** after validation
- `BranchPythonOperator` routes to register or reject based on accuracy ≥ 0.80
- `data_validation` intentionally fails on attempt 1 to demonstrate Airflow retry behavior

---

## Experiment Results

| Experiment | Model | Parameters | Accuracy | F1-Score | Result |
|------------|-------|-----------|----------|----------|--------|
| Run 1 | RandomForest | n=200, depth=10 | 0.832 | 0.786 | ✅ Registered |
| Run 2 | RandomForest | n=50, depth=3 | 0.799 | 0.735 | ❌ Rejected |
| Run 3 | LogisticRegression | C=1.0 | 0.804 | 0.755 | ✅ Registered |

**Best model:** Run 1 (Random Forest, n=200, depth=10) — highest accuracy (83.2%) and F1-score (78.6%).

---

## Troubleshooting

**DAG not appearing in Airflow UI:**
```bash
python3 ~/mlops_project/dags/mlops_airflow_mlflow_pipeline.py
# Check for syntax errors in the output
```

**MLflow runs not showing in UI:**
```bash
# Make sure MLflow server uses the absolute path to mlflow.db
# Use 4 slashes: sqlite:////home/username/...
pkill -f "mlflow server"
mlflow server --backend-store-uri sqlite:////home/YOUR_USERNAME/mlops_project/mlruns/mlflow.db ...
```

**Task failing with OSError (directory not found):**
```bash
# Check all paths in the DAG file match your actual username
grep "/home/" ~/mlops_project/dags/mlops_airflow_mlflow_pipeline.py
```

**Retry not working (task fails permanently):**
```bash
rm -f /tmp/airflow_validation_attempted.flag
# Then clear and re-run the task in Airflow UI
```

**ModuleNotFoundError:**
```bash
source ~/mlops_project/mlops_env/bin/activate
pip install -r requirements.txt
```

---

## Dependencies

```
apache-airflow==2.8.1
mlflow==2.10.2
scikit-learn==1.4.0
pandas==2.1.4
numpy==1.26.3
joblib==1.3.2
```

---

## License

This project is submitted as academic coursework.

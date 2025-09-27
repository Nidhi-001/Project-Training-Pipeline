import os
import hydra
from omegaconf import DictConfig, OmegaConf
import importlib
import pandas as pd
import logging
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error
from sklearn.metrics import r2_score

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SKPipeline

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from sklearn.metrics import roc_curve, auc, precision_recall_curve
import numpy as np


# Set the environment variable to enable system metrics logging
os.environ["MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"] = "true"


# Hydra logging
log = logging.getLogger(__name__)

def to_python(obj):
    """Convert Hydra DictConfig to plain Python objects."""
    if isinstance(obj, DictConfig):
        return OmegaConf.to_container(obj, resolve=True)
    return obj

@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):

    # ---------------------
    # Setup MLflow
    # ---------------------
    mlflow.set_tracking_uri("file:///C:/Users/gupta/Desktop/p01/mlruns")
    mlflow.set_experiment("model_comparisons")

    # ---------------------
    # Load dataset dynamically
    
    module = importlib.import_module(cfg.dataset.loader.module)
    loader_func = getattr(module, cfg.dataset.loader.function)
    data = loader_func(**cfg.dataset.loader.get("params", {}))
    
    X = pd.DataFrame(data=data.data, columns=data.feature_names)
    y = pd.Series(data=data.target, name=cfg.dataset.target)

    # Detect task
    task = cfg.dataset.get("type")
    if not task:
        task = "classification" if y.nunique() < 20 or y.dtype == "object" else "regression"
    log.info(f"Detected task: {task}, target dtype: {y.dtype}, unique values: {y.nunique()}")

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ---------------------
    # Detect numerical & categorical columns
    # ---------------------
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    # ---------------------
    # Load model dynamically
    # ---------------------
    # model_cfg = cfg.model
    # model_name = model_cfg.get("name", "custom_model")

    # model_name = cfg.model_name  # use model name from config
    # model_cfg = getattr(cfg, model_name)

    # Use the config file name (logistic, random, gradient, xgboost, etc.)
    model_cfg = cfg.model
    model_name = cfg.model._target_ if "target" in cfg.model else cfg.model.get("name")



    if task == "classification":
        model_class = getattr(importlib.import_module(model_cfg.module), model_cfg.class_classification)
        scoring = model_cfg.scoring_classification
    else:
        if "class_regression" in model_cfg:
            model_class = getattr(importlib.import_module(model_cfg.module), model_cfg.class_regression)
            scoring = model_cfg.scoring_regression
        else:
            log.warning(f"Skipping {model_name}: regression not supported")
            return

    # ---------------------
    # Build preprocessing pipeline
    # ---------------------
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', SKPipeline([
                ('imputer', SimpleImputer(strategy='mean')),
                ('scaler', StandardScaler())
            ]), numerical_cols),
            ('cat', SKPipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore'))
            ]), categorical_cols)
        ]
    )

    # Full pipeline: preprocessing + model
    pipeline = SKPipeline(steps=[
        ('preprocessor', preprocessor),
        ('estimator', model_class(**to_python(model_cfg.params)))
    ])

    # ---------------------
    # Setup GridSearchCV
    # ---------------------
    param_grid = to_python(model_cfg.hyperparams.param_grid)
    # Prefix all param names with 'estimator__' for pipeline
    param_grid = {f"estimator__{k}": v for k, v in param_grid.items()}
    cv = to_python(model_cfg.get("cv", 5))
    scoring = to_python(scoring)

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        verbose=2
    )

    # ---------------------
    # MLflow run
    # ---------------------
    with mlflow.start_run(run_name=model_name):
        grid.fit(X_train, y_train)
        log.info(f"Best Params: {grid.best_params_}")

        # Log parameters
        mlflow.log_params(grid.best_params_)
        mlflow.log_param("cv", cv)
        mlflow.log_param("dataset", cfg.dataset.name)
        mlflow.log_param("task", task)

        # ---------------------
        # Evaluate
        # ---------------------
        y_pred = grid.best_estimator_.predict(X_test)

        if task == "classification":
            acc = accuracy_score(y_test, y_pred)
            log.info(f"Accuracy: {acc:.4f}")
            mlflow.log_metric("accuracy", acc)

            # Save classification report
            report = classification_report(y_test, y_pred, output_dict=True)
            # Log all metrics from report
            for label, metrics in report.items():
                if isinstance(metrics, dict):  # class-level or avg-level
                    for metric_name, value in metrics.items():
                        mlflow.log_metric(f"{label}_{metric_name}", value)

            #save json report in mlflow
            mlflow.log_dict(report, "classification_report.json")

            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(6, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=grid.best_estimator_.named_steps['estimator'].classes_,
                        yticklabels=grid.best_estimator_.named_steps['estimator'].classes_)
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            plt.title("Confusion Matrix")
            plt.tight_layout()
            plt.savefig("confusion_matrix.png")
            mlflow.log_artifact("confusion_matrix.png")
            plt.close()

            # ---------------------
            # ROC Curve (binary only)
            # ---------------------
            if len(grid.best_estimator_.named_steps['estimator'].classes_) == 2 and \
            hasattr(grid.best_estimator_.named_steps['estimator'], "predict_proba"):

                y_prob = grid.best_estimator_.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_prob)
                roc_auc = auc(fpr, tpr)
                mlflow.log_metric("roc_auc", roc_auc)

                plt.figure(figsize=(6, 6))
                plt.plot(fpr, tpr, color="blue", lw=2, label=f"AUC = {roc_auc:.2f}")
                plt.plot([0, 1], [0, 1], color="red", linestyle="--")
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title("ROC Curve")
                plt.legend(loc="lower right")
                plt.tight_layout()
                plt.savefig("roc_curve.png")
                mlflow.log_artifact("roc_curve.png")
                plt.close()

                # ---------------------
                # Precision-Recall Curve
                # ---------------------
                if hasattr(grid.best_estimator_.named_steps['estimator'], "predict_proba"):
                    y_prob = grid.best_estimator_.predict_proba(X_test)[:, 1]
                elif hasattr(grid.best_estimator_.named_steps['estimator'], "decision_function"):
                    y_prob = grid.best_estimator_.decision_function(X_test)
                else:
                    y_prob = None

                if y_prob is not None:
                    precision, recall, _ = precision_recall_curve(y_test, y_prob)
                    plt.figure(figsize=(6,6))
                    plt.plot(recall, precision, color="green", lw=2)
                    plt.xlabel("Recall")
                    plt.ylabel("Precision")
                    plt.title("Precision-Recall Curve")
                    plt.tight_layout()
                    plt.savefig("precision_recall_curve.png")
                    mlflow.log_artifact("precision_recall_curve.png")
                    plt.close()
        else:
            mse = mean_squared_error(y_test, y_pred)
            rmse = mse ** 0.5
            r2=r2_score(y_test,y_pred)
            log.info(f"MSE: {mse:.5f}, RMSE: {rmse:.5f},R2: {r2:.5f}")
            mlflow.log_metric("mse", mse)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("r2_score",r2)


            # Prediction vs Actual
            plt.figure(figsize=(4,4))
            plt.scatter(y_test, y_pred, alpha=0.7)
            plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
            plt.xlabel("Actual")
            plt.ylabel("Predicted")
            plt.title("Prediction vs Actual")
            plt.tight_layout()
            plt.savefig("prediction_vs_actual.png")
            mlflow.log_artifact("prediction_vs_actual.png")
            plt.close()

            # Residuals Plot
            residuals = y_test - y_pred
            plt.figure(figsize=(6, 4))
            plt.scatter(y_pred, residuals, alpha=0.7)
            plt.axhline(0, color='red', linestyle='--')
            plt.xlabel("Predicted")
            plt.ylabel("Residuals (Actual - Predicted)")
            plt.title("Residuals Plot")
            plt.tight_layout()
            plt.savefig("residuals_plot.png")
            mlflow.log_artifact("residuals_plot.png")
            plt.close()

        # ---------------------
        # Save model
        # ---------------------
        from mlflow.models.signature import infer_signature
        signature = infer_signature(X_train, grid.best_estimator_.predict(X_train))


        mlflow.sklearn.log_model(
            sk_model=grid.best_estimator_,
            name=model_name,
            input_example=X_test.head(5),
            signature=signature
        
        )

       
        # Save config & script for reproducibility
        mlflow.log_dict(to_python(cfg), "config_used.yaml")
        mlflow.log_artifact("train.py")

        
        


if __name__ == "__main__":
    main()

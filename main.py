import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
import joblib


def load_data(file_path):
    df = pd.read_csv(file_path, sep=";")
    return df


def create_pipeline(classifier):
    # Definindo colunas
    campos_categoricos = ["SEX", "EDUCATION", "MARRIAGE"]
    campos_numericos = [
        "LIMIT_BAL",
        "AGE",
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "PAY_4",
        "PAY_5",
        "PAY_6",
        "BILL_AMT1",
        "BILL_AMT2",
        "BILL_AMT3",
        "BILL_AMT4",
        "BILL_AMT5",
        "BILL_AMT6",
        "PAY_AMT1",
        "PAY_AMT2",
        "PAY_AMT3",
        "PAY_AMT4",
        "PAY_AMT5",
        "PAY_AMT6",
    ]

    # Preprocessamento
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), campos_numericos),
            ("cat", OneHotEncoder(handle_unknown="ignore"), campos_categoricos),
        ]
    )

    # Pipeline
    clf = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])

    return clf


def train_and_select_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "LogisticRegression": {
            "model": LogisticRegression(max_iter=1000),
            "params": {"classifier__C": [0.1, 1.0, 10.0]},
        },
        "RandomForest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [None, 10, 20],
            },
        },
    }

    best_model = None
    best_score = -1

    for name, config in models.items():
        print(f"Treinando {name}...")
        pipeline = create_pipeline(config["model"])
        grid = GridSearchCV(pipeline, config["params"], cv=3, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)

        print(f"Melhor F1-score para {name}: {grid.best_score_:.4f}")

        if grid.best_score_ > best_score:
            best_score = grid.best_score_
            best_model = grid.best_estimator_

    # Avaliação final
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    print("\nRelatório de Classificação Final:")
    print(classification_report(y_test, y_pred))
    print(f"ROC AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

    return best_model


class InferenceModule:
    def __init__(self, model):
        self.model = model

    def predict(self, data):
        """
        data: DataFrame ou dict com as colunas necessárias
        """
        if isinstance(data, dict):
            data = pd.DataFrame([data])

        prediction = self.model.predict(data)[0]
        probabilities = self.model.predict_proba(data)[0]

        result = {
            "inadimplente": bool(prediction),
            "score": float(round(probabilities[1] * 100, 2)),  # Risco de 0 a 100
            "distribuicao_probabilidade": {
                "nao_inadimplente": float(round(probabilities[0], 4)),
                "inadimplente": float(round(probabilities[1], 4)),
            },
        }
        return result


if __name__ == "__main__":
    df = load_data("default_of_credit_card_clients.csv")
    X = df.drop(["ID", "default payment next month"], axis=1)
    y = df["default payment next month"]

    best_clf = train_and_select_model(X, y)

    # Salvar modelo
    joblib.dump(best_clf, "melhor_model.pkl")

    inference = InferenceModule(best_clf)

    sample_data = X.iloc[0].to_dict()
    print("\nExemplo de Inferência:")
    result = inference.predict(sample_data)
    print(result)

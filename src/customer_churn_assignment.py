"""
Amaç: Müşteri ayrılma tahmini için temel makine öğrenmesi akışını uygulamak.
Kütüphaneler: pandas, numpy ve scikit-learn.
Çalıştırma adımları:
    1. Proje klasörüne gidin.
    2. python src/customer_churn_assignment.py komutunu çalıştırın.
"""

from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def create_dataset(path: Path) -> pd.DataFrame:
    """Veri setini yoksa oluşturup CSV olarak kaydeder."""
    if path.exists():
        return pd.read_csv(path)

    rng = random.Random(42)
    rows = []
    for _ in range(180):
        age = rng.randint(18, 70)
        income = rng.randint(25000, 140000)
        subscription_months = rng.randint(1, 72)
        support_tickets = rng.randint(0, 8)
        city = rng.choice(["Ankara", "İstanbul", "Izmir", "Bursa", "Adana"])
        membership_type = rng.choice(["standart", "gold", "premium"])

        churn_score = 0
        if support_tickets >= 3 and income < 60000:
            churn_score += 2
        if subscription_months > 48 and rng.random() < 0.25:
            churn_score += 1
        if membership_type == "standart" and rng.random() < 0.2:
            churn_score += 1
        if city == "İstanbul" and rng.random() < 0.15:
            churn_score += 1

        churn = 1 if churn_score >= 2 else 0
        rows.append(
            [
                age,
                income,
                subscription_months,
                support_tickets,
                city,
                membership_type,
                churn,
            ]
        )

    df = pd.DataFrame(
        rows,
        columns=[
            "age",
            "income",
            "subscription_months",
            "support_tickets",
            "city",
            "membership_type",
            "churn",
        ],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Sayısal sütunlarda medyan, kategoriklerde mod ile eksik değerleri doldurur."""
    for column in df.columns:
        if df[column].isnull().any():
            if pd.api.types.is_numeric_dtype(df[column]):
                df[column] = df[column].fillna(df[column].median())
            else:
                df[column] = df[column].fillna(df[column].mode()[0])
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Anlamlı yeni özellikler ekler."""
    df = df.copy()
    df["income_group"] = pd.cut(
        df["income"],
        bins=[0, 50000, 100000, np.inf],
        labels=["low", "medium", "high"],
    )
    df["subscription_years"] = (df["subscription_months"] / 12).round(1)
    df["support_tickets_high"] = (df["support_tickets"] >= 3).astype(int)
    return df


def build_pipelines() -> dict:
    """Ön işleme ve modeller için pipeline'lar oluşturur."""
    numeric_features = ["age", "income", "subscription_months", "support_tickets", "subscription_years", "support_tickets_high"]
    categorical_features = ["city", "membership_type", "income_group"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    models = {
        "Logistic Regression": Pipeline(
            [
                ("preprocess", preprocessor),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "KNN": Pipeline(
            [
                ("preprocess", preprocessor),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
    }
    return models


def evaluate_model(model, X_val, y_val) -> dict:
    """Validation seti üzerinde temel metrikleri hesaplar."""
    preds = model.predict(X_val)
    return {
        "accuracy": accuracy_score(y_val, preds),
        "precision": precision_score(y_val, preds, zero_division=0),
        "recall": recall_score(y_val, preds, zero_division=0),
        "f1": f1_score(y_val, preds, zero_division=0),
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "customer_churn.csv"

    df = create_dataset(data_path)
    print("İlk 5 satır:")
    print(df.head())
    print("\nSatır-Sütun Sayısı:", df.shape)
    print("\nHedef Değişken Dağılımı:")
    print(df["churn"].value_counts(normalize=True).to_string())

    df = handle_missing_values(df)
    df = add_features(df)

    print("\nEksik Değer Kontrolü:")
    print(df.isnull().sum())

    feature_columns = [
        "age",
        "income",
        "subscription_months",
        "support_tickets",
        "city",
        "membership_type",
        "income_group",
        "subscription_years",
        "support_tickets_high",
    ]
    X = df[feature_columns]
    y = df["churn"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp,
    )

    print("\nEğitim / Validation / Test boyutları:")
    print(f"Train: {X_train.shape[0]} satır")
    print(f"Validation: {X_val.shape[0]} satır")
    print(f"Test: {X_test.shape[0]} satır")

    models = build_pipelines()
    validation_results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        validation_results[name] = evaluate_model(model, X_val, y_val)
        print(f"\n{name} Validation Sonuçları")
        print(f"Accuracy: {validation_results[name]['accuracy']:.3f}")
        print(f"Precision: {validation_results[name]['precision']:.3f}")
        print(f"Recall: {validation_results[name]['recall']:.3f}")
        print(f"F1-score: {validation_results[name]['f1']:.3f}")

    best_model_name = max(validation_results, key=lambda name: validation_results[name]["f1"])
    best_model = models[best_model_name]
    test_predictions = best_model.predict(X_test)

    test_accuracy = accuracy_score(y_test, test_predictions)
    test_precision = precision_score(y_test, test_predictions, zero_division=0)
    test_recall = recall_score(y_test, test_predictions, zero_division=0)
    test_f1 = f1_score(y_test, test_predictions, zero_division=0)
    test_confusion = confusion_matrix(y_test, test_predictions)

    print(f"\nSeçilen model: {best_model_name}")
    print("Test seti sonuçları:")
    print(f"Accuracy: {test_accuracy:.3f}")
    print(f"Precision: {test_precision:.3f}")
    print(f"Recall: {test_recall:.3f}")
    print(f"F1-score: {test_f1:.3f}")
    print("Confusion Matrix:")
    print(test_confusion)

    if best_model_name == "Logistic Regression":
        comment = (
            "Logistic Regression daha iyi performans gösterdi çünkü veri seti küçük "
            "ve ilişkiler nispeten doğrusaldı; bu da basit bir sınıflandırıcıya iyi genelleme sağladı."
        )
    else:
        comment = (
            "KNN daha iyi performans gösterdi çünkü benzer müşteri profilleri arasında güçlü "
            "yerel örüntüler vardı; bu da komşu tabanlı bir yaklaşımı avantajlı kıldı."
        )

    print("\nKısa yorum:")
    print(comment)


if __name__ == "__main__":
    main()

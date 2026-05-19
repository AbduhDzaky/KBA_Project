import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train_and_evaluate_model(df):
    """
    Fungsi untuk melatih model Machine Learning berdasarkan data yang diinputkan.
    
    Parameter:
    df (pd.DataFrame): Dataframe bersih hasil upload dari dashboard.
    
    Return:
    model, accuracy, conf_matrix, class_report
    """
    
    # 1. Pastikan kolom target ada di dalam data yang diupload
    if "profit_status" not in df.columns:
        raise ValueError("Data yang diupload tidak memiliki kolom target 'profit_status'.")

    # Target machine learning
    y = df["profit_status"]

    # Fitur yang digunakan untuk prediksi
    features = [
        "sales", "quantity", "discount", "shipping_cost", 
        "shipping_days", "segment", "market", "region", 
        "category", "sub_category", "ship_mode", "order_priority"
    ]
    
    # Pastikan semua fitur ada di data yang diupload
    missing_features = [f for f in features if f not in df.columns]
    if missing_features:
        raise ValueError(f"Data kehilangan fitur berikut: {missing_features}")

    X = df[features]

    # Kolom numerik dan kategori
    numeric_features = [
        "sales", "quantity", "discount", "shipping_cost", "shipping_days"
    ]

    categorical_features = [
        "segment", "market", "region", "category", "sub_category", 
        "ship_mode", "order_priority"
    ]

    # Preprocessing untuk data kategori
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features)
        ]
    )

    # Model machine learning
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ))
        ]
    )

    # Membagi data training dan testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Melatih model
    model.fit(X_train, y_train)

    # Prediksi
    y_pred = model.predict(X_test)

    # Evaluasi
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)

    # Mengembalikan hasil agar bisa ditangkap dan ditampilkan oleh dashboard
    return model, accuracy, conf_matrix, class_report
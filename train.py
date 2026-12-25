"""Klasifikasi game laris dari Platform & Genre.  Jalankan: python train.py"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

DIR = Path(__file__).parent
FITUR = ["Platform", "Genre"]

df = pd.read_csv(DIR / "vgsales.csv").dropna(subset=["Name", "Global_Sales", *FITUR])
X, grup = df[FITUR], df["Name"]

# Bagi data: judul yang sama tidak boleh ada di train dan test
bagi = StratifiedGroupKFold(5, shuffle=True, random_state=42)
awal = (df["Global_Sales"] > df["Global_Sales"].median()).astype(int)
tr, te = next(bagi.split(X, awal, grup))
ambang = df["Global_Sales"].iloc[tr].median()   # dihitung dari data latih saja
y = (df["Global_Sales"] > ambang).astype(int)

prep = ColumnTransformer([("kat", OneHotEncoder(handle_unknown="ignore"), FITUR)])
kandidat = {
    "Logistic Regression": (LogisticRegression(max_iter=1000), {"model__C": [0.01, 0.1, 1, 10]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=42),
                      {"model__max_depth": [4, 6, 10, None], "model__min_samples_leaf": [5, 20, 50]}),
    "Random Forest": (RandomForestClassifier(random_state=42),
                      {"model__n_estimators": [200], "model__max_depth": [6, 10, None],
                       "model__min_samples_leaf": [5, 20]}),
}

hasil, model = [], {}
for nama, (algo, grid) in kandidat.items():
    cari = GridSearchCV(Pipeline([("prep", prep), ("model", algo)]), grid,
                        cv=StratifiedGroupKFold(5, shuffle=True, random_state=1),
                        scoring="f1", n_jobs=-1)
    cari.fit(X.iloc[tr], y.iloc[tr], groups=grup.iloc[tr])
    m = model[nama] = cari.best_estimator_
    p, prob, yt = m.predict(X.iloc[te]), m.predict_proba(X.iloc[te])[:, 1], y.iloc[te]
    hasil.append({"Model": nama, "CV F1": cari.best_score_, "Accuracy": accuracy_score(yt, p),
                  "Precision": precision_score(yt, p), "Recall": recall_score(yt, p),
                  "F1": f1_score(yt, p), "ROC AUC": roc_auc_score(yt, prob)})

tabel = pd.DataFrame(hasil).sort_values("CV F1", ascending=False)
terbaik = tabel.iloc[0]["Model"]
print(tabel.round(3).to_string(index=False))
print("Model terbaik:", terbaik, "| ambang laris:", ambang, "juta kopi")

joblib.dump({"model": model[terbaik], "nama": terbaik, "hasil": tabel, "ambang": ambang,
             "cm": confusion_matrix(y.iloc[te], model[terbaik].predict(X.iloc[te])),
             "data": df[FITUR].assign(Laris=y)}, DIR / "model.joblib")
print("Tersimpan: model.joblib")

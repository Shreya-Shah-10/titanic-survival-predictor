import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["Age", "SibSp", "Parch", "Fare"]
CATEGORICAL = ["Pclass", "Sex", "Embarked"]

df = pd.read_csv("data/train.csv")
X = df[NUMERIC + CATEGORICAL]
y = df["Survived"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Fill gaps and encode text inside the pipeline, so validation data never leaks in
prep = ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), NUMERIC),
    ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
])
model = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000))])

scores = cross_val_score(model, X_train, y_train, cv=5)
print(f"Cross-validation accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")

model.fit(X_train, y_train)
pred = model.predict(X_val)
print(confusion_matrix(y_val, pred))
print(classification_report(y_val, pred))

model.fit(X, y)  # final model uses all labelled data
joblib.dump(model, "models/titanic.joblib")
print("Model saved to models/titanic.joblib")

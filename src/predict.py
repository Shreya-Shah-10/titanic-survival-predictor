import joblib
import pandas as pd

model = joblib.load("models/titanic.joblib")
test = pd.read_csv("data/test.csv")
cols = ["Age", "SibSp", "Parch", "Fare", "Pclass", "Sex", "Embarked"]
result = pd.DataFrame({"PassengerId": test["PassengerId"],
                       "Survived": model.predict(test[cols])})
result.to_csv("outputs/submission.csv", index=False)
print("Saved outputs/submission.csv")

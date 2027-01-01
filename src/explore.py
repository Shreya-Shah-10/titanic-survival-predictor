import pandas as pd

df = pd.read_csv("data/train.csv")
print(df.head())
df.info()
print("\nMissing values:\n", df.isna().sum())
for col in ["Sex", "Pclass", "Embarked"]:
    print("\nSurvival rate by", col)
    print(df.groupby(col)["Survived"].mean())

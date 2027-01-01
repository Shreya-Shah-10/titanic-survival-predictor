# Titanic Survival Predictor

## Structure
    titanic-survival/
    ├── data/             train.csv, test.csv (you download these)
    ├── models/           saved model
    ├── outputs/          submission.csv
    ├── src/
    │   ├── explore.py    look at the data
    │   ├── train.py      clean, train, evaluate, save
    │   └── predict.py    make the Kaggle submission
    ├── requirements.txt
    └── .gitignore

## 1. Setup
Install Python 3, then open a terminal in this folder.

    python -m venv .venv
    .venv\Scripts\activate          (Windows)
    source .venv/bin/activate       (Mac/Linux)
    pip install -r requirements.txt

## 2. Download the data
1. Sign in at https://www.kaggle.com
2. Open https://www.kaggle.com/competitions/titanic
3. Click "Join Competition" and accept the rules (Kaggle may ask you to verify your account).
4. Open the "Data" tab and click "Download All".
5. Unzip, and copy train.csv and test.csv into data/.

## 3. Run (from the project folder)
    python src/explore.py
    python src/train.py
    python src/predict.py

## 4. Submit
On the competition page, click "Submit Predictions" and upload outputs/submission.csv.

## What to learn at each step
- Explore: which columns are missing values, and which groups survived more.
- Features: numbers are filled and scaled; text is one-hot encoded.
- Split: the model is judged on passengers it did not train on.
- Model: Logistic Regression outputs a survival probability.
- Metrics: accuracy, precision, recall, confusion matrix.

## Next improvements
Add FamilySize (SibSp + Parch + 1), extract Title from Name, then compare with a random forest.
Change one thing at a time and check the cross-validation score.

## Results
Kaggle public score: 0.76555

![Survival rate by sex](outputs/survival_by_sex.png)
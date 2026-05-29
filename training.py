import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler
)

from sklearn.ensemble import AdaBoostClassifier

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv(
    "data/churn.csv"
)

print("Dataset Shape:", df.shape)

# ==========================
# DROP UNNECESSARY COLUMNS
# ==========================

df.drop(
    ["RowNumber", "CustomerId", "Surname"],
    axis=1,
    inplace=True
)

# ==========================
# LABEL ENCODING
# ==========================

categorical_cols = [
    "Geography",
    "Gender"
]

encoders = {}

for col in categorical_cols:

    encoder = LabelEncoder()

    df[col] = encoder.fit_transform(
        df[col]
    )

    encoders[col] = encoder

# ==========================
# FEATURES & TARGET
# ==========================

X = df.drop(
    "Exited",
    axis=1
)

y = df["Exited"]

# ==========================
# TRAIN TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================
# FEATURE SCALING
# ==========================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)

# ==========================
# BASE MODEL
# ==========================

base_model = DecisionTreeClassifier(
    max_depth=2
)

# ==========================
# HYPERPARAMETER TUNING
# ==========================

param_grid = {

    "n_estimators":[
        50,
        100,
        200
    ],

    "learning_rate":[
        0.01,
        0.1,
        1
    ]
}

grid_search = GridSearchCV(

    estimator=AdaBoostClassifier(
        estimator=base_model,
        random_state=42
    ),

    param_grid=param_grid,

    cv=5,

    scoring="accuracy",

    n_jobs=-1
)

grid_search.fit(
    X_train_scaled,
    y_train
)

model = grid_search.best_estimator_

print("\nBest Parameters:")
print(
    grid_search.best_params_
)

# ==========================
# PREDICTIONS
# ==========================

predictions = model.predict(
    X_test_scaled
)

# ==========================
# EVALUATION
# ==========================

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        predictions
    )
)

# ==========================
# SAVE FILES
# ==========================

joblib.dump(
    model,
    "models/adaboost_classifier.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

joblib.dump(
    encoders,
    "models/label_encoders.pkl"
)

df.to_csv(
    "data/cleaned_churn.csv",
    index=False
)

print("\nFiles Saved Successfully")
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline

df = pd.read_csv("Video_Games_Sales.csv")

features = ["Name", "Year_of_Release", "Genre", "Platform", "Publisher", 
            "Critic_Score", "User_Score"]

df = df[features + ["Global_Sales"]]

df["User_Score"] = pd.to_numeric(df["User_Score"], errors="coerce")

df = df.dropna(subset=["Global_Sales"])

df["Critic_Score"] = df["Critic_Score"].fillna(df["Critic_Score"].mean())
df["User_Score"] = df["User_Score"].fillna(df["User_Score"].mean())
df["Year_of_Release"] = df["Year_of_Release"].fillna(df["Year_of_Release"].median())

X = df[features].copy()
y = df["Global_Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

categorical_cols = ["Name", "Genre", "Platform", "Publisher"]
numeric_cols = ["Year_of_Release", "Critic_Score", "User_Score"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numeric_cols)
    ]
)

model = DecisionTreeRegressor(max_depth=12, random_state=42)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
print("Mean Absolute Error:", mae)

errors = (y_pred - y_test).abs()

y_test = y_test.reset_index(drop=True)
y_pred = pd.Series(y_pred).reset_index(drop=True)
X_test = X_test.reset_index(drop=True)
errors = errors.reset_index(drop=True)

top5_idx = errors.nlargest(5).index

print("\nTop 5 Incorrect Predictions:\n")
for i in top5_idx:
    game_name = X_test.loc[i, "Name"]

    print(f"Game:       {game_name}")
    print(f"Predicted:  {y_pred[i]:.2f}M")
    print(f"Actual:     {y_test[i]:.2f}M")
    print(f"Error:      {errors[i]:.2f}M\n")
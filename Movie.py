import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


df = pd.read_csv("Advertising.csv") 

print("Dataset Loaded Successfully!")
print(df.head())
print("\nShape:", df.shape)


print("\nMissing Values:\n", df.isnull().sum())


print("\nDataset Info:")
print(df.info())

print("\nDataset Statistics:")
print(df.describe())


plt.figure(figsize=(6,4))
plt.scatter(df["TV"], df["Sales"])
plt.title("TV Advertising vs Sales")
plt.xlabel("TV Advertising Budget")
plt.ylabel("Sales")
plt.show()

plt.figure(figsize=(6,4))
plt.scatter(df["Radio"], df["Sales"])
plt.title("Radio Advertising vs Sales")
plt.xlabel("Radio Advertising Budget")
plt.ylabel("Sales")
plt.show()

plt.figure(figsize=(6,4))
plt.scatter(df["Newspaper"], df["Sales"])
plt.title("Newspaper Advertising vs Sales")
plt.xlabel("Newspaper Advertising Budget")
plt.ylabel("Sales")
plt.show()


X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]


X_trai, X_test, y_trin, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


lr_model = LinearRegression()
lr_model.fit(X_trai, y_trin)

lr_pred = lr_model.predict(X_test)

print("\n----- Linear Regression Results -----")
print("MAE:", mean_absolute_error(y_test, lr_pred))
print("MSE:", mean_squared_error(y_test, lr_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, lr_pred)))
print("R2 Score:", r2_score(y_test, lr_pred))


rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X_trai, y_trin)

rf_pred = rf_model.predict(X_test)

print("\n----- Random Forest Results -----")
print("MAE:", mean_absolute_error(y_test, rf_pred))
print("MSE:", mean_squared_error(y_test, rf_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, rf_pred)))
print("R2 Score:", r2_score(y_test, rf_pred))

compare = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales (RF)": rf_pred
})

print("\nComparison Table:\n")
print(compare.head(10))


new_data = pd.DataFrame({
    "TV": [150],
    "Radio": [30],
    "Newspaper": [20]
})

predicted_sales = rf_model.predict(new_data)[0]

print("\nPredicted Sales for New Advertising Data:", round(predicted_sales, 2))
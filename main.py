import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv("house_prices.csv")

print("=" * 60)
print("HOUSE PRICE PREDICTION USING LINEAR REGRESSION")
print("=" * 60)

print("\nFirst 5 Rows of Dataset")
print("-" * 30)
print(data.head())

print("\nDataset Shape")
print("-" * 30)
print(data.shape)

print("\nDataset Information")
print("-" * 30)
data.info()

print("\nStatistical Summary")
print("-" * 30)
print(data.describe())

print("\nMissing Values")
print("-" * 30)
print(data.isnull().sum())

X = data[['Square_Feet', 'Bedrooms', 'Bathrooms']]
y = data['Price']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

print("\nModel Equation")
print("-" * 30)
print(f"Intercept : {model.intercept_:.2f}")

for feature, coefficient in zip(X.columns, model.coef_):
    print(f"{feature:15} : {coefficient:.2f}")

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

print("\nModel Performance")
print("-" * 30)
print(f"Mean Absolute Error  : {mae:.2f}")
print(f"Mean Squared Error   : {mse:.2f}")
print(f"Root Mean Squared Error : {rmse:.2f}")
print(f"R² Score             : {r2:.4f}")

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": predictions.round(2)
})

print("\nActual vs Predicted Prices")
print("-" * 30)
print(comparison.head(10))

plt.figure(figsize=(8,6))

plt.scatter(
    y_test,
    predictions,
    color="blue",
    edgecolors="black",
    s=70,
    alpha=0.8
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linewidth=2,
    label="Perfect Prediction"
)

plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.grid(True)
plt.legend()

plt.savefig("house_price_prediction.png")

plt.show()

print("\n")
print("HOUSE PRICE PREDICTION")

while True:

    sqft = float(input("\nEnter Square Feet : "))
    bedrooms = int(input("Enter Bedrooms    : "))
    bathrooms = int(input("Enter Bathrooms   : "))

    new_house = pd.DataFrame({
        "Square_Feet": [sqft],
        "Bedrooms": [bedrooms],
        "Bathrooms": [bathrooms]
    })

    predicted_price = model.predict(new_house)

    print("\nPrediction Result")
    print("-" * 30)
    print(f"Square Feet        : {sqft}")
    print(f"Bedrooms           : {bedrooms}")
    print(f"Bathrooms          : {bathrooms}")
    print(f"Estimated Price    : ${predicted_price[0]:,.2f}")

    choice = input("\nDo you want to predict another house? (yes/no): ").lower()

    if choice != "yes":
        break

print("\nThank you for using the House Price Prediction System!")
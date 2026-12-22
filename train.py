import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# Step 1: Load the dataset
print("Loading dataset...")

housing = fetch_california_housing()

X = housing.data
y = housing.target

print("Dataset shape:", X.shape)
print("Features:", housing.feature_names)


# Step 2: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# Step 3: Create the model
model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)


# Step 4: Train the model
print("Training model...")

model.fit(X_train, y_train)


# Step 5: Evaluate the model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"Mean Absolute Error: ${mae * 100000:,.2f}")
print(f"R2 Score: {r2:.4f}")


# Step 6: Save the trained model
joblib.dump(model, "model.joblib")

print("Model saved successfully!")
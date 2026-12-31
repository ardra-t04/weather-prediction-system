
import pandas as pd
import pickle
import os

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score

# Load dataset
print("Loading dataset...")

df = pd.read_csv("weather.csv", sep=None, engine="python")

df.columns = df.columns.str.strip()

# Check required columns
required = [
    "Formatted Date",
    "Summary",
    "Precip Type",
    "Temperature (C)",
    "Apparent Temperature (C)",
    "Humidity",
    "Wind Speed (km/h)",
    "Wind Bearing (degrees)",
    "Visibility (km)",
    "Pressure (millibars)"
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Convert date
df["Formatted Date"] = pd.to_datetime(
    df["Formatted Date"],
    utc=True,
    errors="coerce"
)

df = df.dropna(subset=["Formatted Date"])
df = df.sort_values("Formatted Date").reset_index(drop=True)

# Numeric columns
numeric = [
    "Temperature (C)",
    "Apparent Temperature (C)",
    "Humidity",
    "Wind Speed (km/h)",
    "Wind Bearing (degrees)",
    "Visibility (km)",
    "Pressure (millibars)"
]

for col in numeric:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Clean categorical columns
df["Summary"] = df["Summary"].astype("string").str.strip()
df["Precip Type"] = df["Precip Type"].astype("string").str.strip()

# Time features
df["Hour"] = df["Formatted Date"].dt.hour
df["Month"] = df["Formatted Date"].dt.month
df["Day"] = df["Formatted Date"].dt.day

# Features
features = numeric + ["Hour", "Month", "Day"]

# Next observation targets
df["Next_Temperature"] = df["Temperature (C)"].shift(-1)
df["Next_Humidity"] = df["Humidity"].shift(-1)
df["Next_Wind"] = df["Wind Speed (km/h)"].shift(-1)
df["Next_Apparent"] = df["Apparent Temperature (C)"].shift(-1)
df["Next_Summary"] = df["Summary"].shift(-1)
df["Next_Precip"] = df["Precip Type"].shift(-1)

targets = [
    "Next_Temperature",
    "Next_Humidity",
    "Next_Wind",
    "Next_Apparent",
    "Next_Summary",
    "Next_Precip"
]

df = df.dropna(subset=features + targets).copy()

if len(df) < 20:
    raise ValueError("Not enough valid weather records.")

print("Total records:", len(df))

# Split chronologically
split = int(len(df) * 0.8)

if split < 2 or len(df) - split < 1:
    raise ValueError("Not enough records for training and testing.")

X = df[features]

X_train = X.iloc[:split]
X_test = X.iloc[split:]

models = {}

# Train regression models
regression_targets = {
    "temperature": "Next_Temperature",
    "humidity": "Next_Humidity",
    "wind": "Next_Wind",
    "apparent": "Next_Apparent"
}

for name, target in regression_targets.items():

    print("Training", name, "model...")

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, df[target].iloc[:split])

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        df[target].iloc[split:],
        predictions
    )

    print(name, "MAE:", round(mae, 3))

    models[name] = model

# Train summary classifier
print("Training summary model...")

summary_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

summary_model.fit(
    X_train,
    df["Next_Summary"].iloc[:split]
)

print(
    "Summary Accuracy:",
    accuracy_score(
        df["Next_Summary"].iloc[split:],
        summary_model.predict(X_test)
    ) * 100
)

models["summary"] = summary_model

# Train precipitation classifier
print("Training precipitation model...")

precip_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

precip_model.fit(
    X_train,
    df["Next_Precip"].iloc[:split]
)

print(
    "Precipitation Accuracy:",
    accuracy_score(
        df["Next_Precip"].iloc[split:],
        precip_model.predict(X_test)
    ) * 100
)

models["precip"] = precip_model

# Save model
models["features"] = features

MODEL_PATH = "weather_model.pkl"
TEMP_PATH = "weather_model.tmp"

try:
    with open(TEMP_PATH, "wb") as file:
        pickle.dump(models, file)

    os.replace(TEMP_PATH, MODEL_PATH)

    print("\nModel saved successfully!")
    print("Model size:", os.path.getsize(MODEL_PATH), "bytes")

except Exception:
    if os.path.exists(TEMP_PATH):
        os.remove(TEMP_PATH)
    raise

print("Training completed!")

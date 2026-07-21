import pandas as pd
import random

# Reproducible random numbers
random.seed(42)

rows = []

# Generate 100 rows
for _ in range(100):

    # Generate random values within the ranges
    pm25 = round(random.uniform(5.1, 274.4), 1)
    co2 = random.randint(400, 2000)
    temperature = round(random.uniform(23.6, 35.3), 1)
    humidity = round(random.uniform(16.2, 24.1), 1)

    # -----------------------------
    # Linear scaling contributions
    # -----------------------------

    # Humidity (35%)
    humidity_score = (
        (humidity - 16.2) /
        (24.1 - 16.2)
    ) * 35

    # PM2.5 (45%)
    pm25_score = (
        (pm25 - 5.1) /
        (274.4 - 5.1)
    ) * 45

    # CO2 (15%)
    co2_score = (
        (co2 - 400) /
        (2000 - 400)
    ) * 15

    # Temperature (5%)
    # Higher temperature = lower risk
    temperature_score = (
        1 -
        (temperature - 23.6) /
        (35.3 - 23.6)
    ) * 5

    # Final risk index
    risk = (
        humidity_score
        + pm25_score
        + co2_score
        + temperature_score
    )

    # Keep between 0 and 100
    risk = max(0, min(100, risk))

    rows.append([
        pm25,
        co2,
        temperature,
        humidity,
        round(risk, 2)
    ])

# Create dataframe
df = pd.DataFrame(
    rows,
    columns=[
        "pm25",
        "co2",
        "temperature",
        "humidity",
        "bacteria"   # rename if desired
    ]
)

# Save CSV
df.to_csv(
    "training_data.csv",
    index=False
)

print("Generated 100 rows.")
print(df.head())
import pandas as pd 
import numpy as np 

# Set random seed for reproducibility
np.random.seed(42)
n = 10000

# Generate base features
hour_of_day = np.random.randint(0, 24, n)
day_of_week = np.random.randint(0, 7, n)
grid_demand_kw = np.random.uniform(100, 5000, n)
ev_battery_level_pct = np.random.uniform(10, 100, n)
ev_battery_capacity_kwh = np.random.uniform(40, 100, n)
electricity_price_per_kwh = np.random.uniform(0.05, 0.50, n)
solar_generation_kw = np.random.uniform(0, 800, n)
temperature_c = np.random.uniform(-10, 45, n)
ev_connected = np.random.randint(0, 2, n)
user_departure_in_hrs = np.random.uniform(0, 12, n)
grid_stability_score = np.random.uniform(0.0, 1.0, n)
v2g_enabled = np.random.randint(0, 2, n)

# Apply logical rules for transfer direction
transfer_direction = []
energy_transfer_kwh = []

for i in range(n):
    if (ev_connected[i] == 1 and v2g_enabled[i] == 1 and
        grid_demand_kw[i] > 3000 and
        ev_battery_level_pct[i] > 60 and
        user_departure_in_hrs[i] > 4):
        # V2G — EV sends energy to grid
        transfer_direction.append("V2G")
        energy = np.random.uniform(5, 20)
        energy_transfer_kwh.append(round(energy, 2))

    elif (ev_connected[i] == 1 and
          electricity_price_per_kwh[i] < 0.10 and
          ev_battery_level_pct[i] < 40 and
          1 <= hour_of_day[i] <= 6):
        # G2V — EV charges from grid
        transfer_direction.append("G2V")
        energy = np.random.uniform(5, 20)
        energy_transfer_kwh.append(round(-energy, 2))

    else:
        # Idle — no transfer
        transfer_direction.append("Idle")
        energy_transfer_kwh.append(0.0)

# Build the dataframe
df = pd.DataFrame({
    "hour_of_day": hour_of_day,
    "day_of_week": day_of_week,
    "grid_demand_kw": grid_demand_kw.round(2),
    "ev_battery_level_pct": ev_battery_level_pct.round(2),
    "ev_battery_capacity_kwh": ev_battery_capacity_kwh.round(2),
    "electricity_price_per_kwh": electricity_price_per_kwh.round(4),
    "solar_generation_kw": solar_generation_kw.round(2),
    "temperature_c": temperature_c.round(2),
    "ev_connected": ev_connected,
    "user_departure_in_hrs": user_departure_in_hrs.round(2),
    "grid_stability_score": grid_stability_score.round(4),
    "v2g_enabled": v2g_enabled,
    "energy_transfer_kwh": energy_transfer_kwh,
    "transfer_direction": transfer_direction
})

# Save to CSV
df.to_csv("data/voltex_dataset.csv", index=False)

print(f"✅ Dataset generated successfully!")
print(f"📊 Total rows: {len(df)}")
print(f"\n🔋 Transfer Direction Breakdown:")
print(df["transfer_direction"].value_counts())
print(f"\n📋 First 5 rows:")
print(df.head())
"""
Forecast lab: tests a sales forecasting method on REAL data (UCI Online Retail II, UK, 2009-2011)
before we use it in the app.

The test is honest: the last 12 weeks are hidden from the model, it predicts them,
and we compare its predictions with what really happened. We also compare it with
two simple rules, because a forecast is only useful if it beats easy guesses.

Run it:  python forecast_lab.py
Needs:   data/uci_daily_sales.csv  (made by prepare_uci.py)
Creates: forecast_test.html  (a chart you can open in your browser)
"""

import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

TEST_WEEKS = 12

# ---------- 1. Daily sales -> weekly sales ----------
daily = pd.read_csv("data/uci_daily_sales.csv", parse_dates=["date"])
weekly = daily.set_index("date")["revenue"].resample("W").sum()
weekly = weekly.iloc[1:-1]  # drop the first and last weeks, which are only partly in the data
print(f"Weeks of real sales data: {len(weekly)} ({weekly.index[0]:%d %b %Y} to {weekly.index[-1]:%d %b %Y})")

# ---------- 2. Features: what the model looks at to make a prediction ----------
# For each week, the model sees: the last 4 weeks' sales, their average,
# and the sales of the SAME week one year earlier (to learn yearly patterns like Christmas).
data = pd.DataFrame({"sales": weekly})
for lag in [1, 2, 3, 4]:
    data[f"last_{lag}_weeks_ago"] = data["sales"].shift(lag)
data["average_last_4_weeks"] = data["sales"].shift(1).rolling(4).mean()
data["same_week_last_year"] = data["sales"].shift(52)
# The same 4 weeks one year earlier, to measure how much the shop has grown since last year
data["average_same_4_weeks_last_year"] = data["sales"].shift(53).rolling(4).mean()
data = data.dropna()  # the first year has no "same week last year", so it can't be used for training
features = ["last_1_weeks_ago", "last_2_weeks_ago", "last_3_weeks_ago", "last_4_weeks_ago",
            "average_last_4_weeks", "same_week_last_year"]
print(f"Weeks usable for training and testing: {len(data)}")

# ---------- 3. Split: hide the last 12 weeks ----------
train, test = data.iloc[:-TEST_WEEKS], data.iloc[-TEST_WEEKS:]
print(f"Training on {len(train)} weeks, testing on the last {len(test)} weeks\n")

# ---------- 4. Method A: Linear Regression (a machine learning model) ----------
model = LinearRegression()
model.fit(train[features], train["sales"])
regression_prediction = model.predict(test[features])

# ---------- 5. Method B: Seasonal forecast with growth ----------
# Same week last year x (last 4 weeks / the same 4 weeks last year).
# It copies last year's seasonal pattern (Christmas, Dashain...) and adjusts for recent growth.
growth = test["average_last_4_weeks"] / test["average_same_4_weeks_last_year"]
seasonal_prediction = test["same_week_last_year"] * growth

# ---------- 6. Simple rules to compare against ----------
rule_last_week = test["last_1_weeks_ago"]      # "next week will be like last week"
rule_last_year = test["same_week_last_year"]   # "next week will be like the same week last year"

results = []
for name, prediction in [("Seasonal forecast with growth", seasonal_prediction),
                         ("Linear Regression model", regression_prediction),
                         ("Simple rule: same as last week", rule_last_week),
                         ("Simple rule: same week last year", rule_last_year)]:
    results.append({
        "Method": name,
        "Average error (£)": round(mean_absolute_error(test["sales"], prediction)),
        "Average error (%)": f"{mean_absolute_percentage_error(test['sales'], prediction):.1%}",
    })
results = pd.DataFrame(results)
print(results.to_string(index=False))

best = results.loc[results["Average error (£)"].idxmin(), "Method"]
print(f"\nMost accurate on the hidden weeks: {best}")

# ---------- 7. Chart: real sales vs predictions ----------
figure = go.Figure()
figure.add_scatter(x=weekly.index, y=weekly.values, name="Real sales", line=dict(color="#2E7D5B"))
figure.add_scatter(x=test.index, y=seasonal_prediction, name="Seasonal forecast with growth",
                   line=dict(color="#C2553D", dash="dash", width=3))
figure.add_scatter(x=test.index, y=regression_prediction, name="Linear Regression",
                   line=dict(color="#2F5D8C", dash="dash"))
figure.add_scatter(x=test.index, y=rule_last_year, name="Same week last year",
                   line=dict(color="#999999", dash="dot"))
figure.update_layout(title="Testing the forecast on the last 12 weeks of real sales (hidden from the model)",
                     yaxis_title="Weekly sales (£)", height=500)
figure.write_html("forecast_test.html", include_plotlyjs="cdn")
print("\nChart saved: open forecast_test.html in your browser")

import os
from datetime import date

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# ---------- Page setup ----------
st.set_page_config(page_title="HisabKitab AI", page_icon="🧾", layout="wide")

# Colours used in every chart, so the dashboard looks consistent
GREEN = "#2E7D5B"   # sales / money in
RED = "#C2553D"     # expenses / money out
BLUE = "#2F5D8C"    # profit


# ---------- Helpers ----------
def npr(amount):
    """Format a number the Nepali way, e.g. 623450 -> 'Rs 6,23,450'."""
    amount = int(round(amount))
    sign = "-" if amount < 0 else ""
    digits = str(abs(amount))
    if len(digits) > 3:
        last_three = digits[-3:]
        rest = digits[:-3]
        # group the rest in twos (lakh, crore)
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        digits = ",".join(groups) + "," + last_three
    return f"{sign}Rs {digits}"


@st.cache_data
def load_sample_data():
    sales = pd.read_csv("data/sample_sales.csv", parse_dates=["date"])
    expenses = pd.read_csv("data/sample_expenses.csv", parse_dates=["date"])
    purchases = pd.read_csv("data/sample_purchases.csv", parse_dates=["date"])
    return sales, expenses, purchases


@st.cache_resource
def load_categorizer():
    """Load the trained expense model (made by train_categorizer.py), if it exists."""
    path = "models/expense_categorizer.joblib"
    return joblib.load(path) if os.path.exists(path) else None


sales, expenses, purchases = load_sample_data()
categorizer = load_categorizer()

# Expenses and purchases the user adds in the app are remembered while the page is open
if "new_expenses" not in st.session_state:
    st.session_state.new_expenses = []
if "new_purchases" not in st.session_state:
    st.session_state.new_purchases = []
if st.session_state.new_expenses:
    expenses = pd.concat([expenses, pd.DataFrame(st.session_state.new_expenses)], ignore_index=True)
if st.session_state.new_purchases:
    purchases = pd.concat([purchases, pd.DataFrame(st.session_state.new_purchases)], ignore_index=True)

# Inventory always uses ALL history up to the end of the chosen period (stock carries over)
all_sales, all_purchases = sales.copy(), purchases.copy()


# ---------- Sidebar: choose the period ----------
with st.sidebar:
    st.header("🧾 HisabKitab AI")
    st.caption("Smart accounts for small shops")
    st.divider()

    st.subheader("📅 Period")
    first_day = sales["date"].min().date()
    last_day = sales["date"].max().date()
    period = st.date_input("Show data from", (first_day, last_day),
                           min_value=first_day, max_value=last_day)

    st.divider()
    st.info("Showing **sample data** for a made-up phone-case shop in Kathmandu.")

# The date picker returns one date while the user is still choosing the second one
if len(period) != 2:
    st.stop()
start, end = pd.Timestamp(period[0]), pd.Timestamp(period[1])

sales = sales[(sales["date"] >= start) & (sales["date"] <= end)]
expenses = expenses[(expenses["date"] >= start) & (expenses["date"] <= end)]


# ---------- Header ----------
st.title("🧾 HisabKitab AI")
st.markdown("Your shop's accounts at a glance: **what came in, what went out, and what's left.**")


# ---------- Add an expense (the AI suggests the category) ----------
CATEGORIES = ["Rent", "Salary", "Stock", "Utilities", "Transport", "Marketing", "Supplies", "Miscellaneous"]

def save_expense():
    """Save the expense from the form, then clear the form. Runs when the Save button is clicked."""
    if st.session_state.expense_amount <= 0:
        st.session_state.expense_error = "Please enter an amount."
        return
    st.session_state.new_expenses.append({
        "date": pd.Timestamp(st.session_state.expense_date),
        "description": st.session_state.expense_text,
        "amount": float(st.session_state.expense_amount),
        "category": st.session_state.expense_category,
    })
    st.session_state.expense_saved = (f"Saved: {st.session_state.expense_text} "
                                      f"({npr(st.session_state.expense_amount)}) as {st.session_state.expense_category}")
    # Clear the form for the next expense
    st.session_state.expense_text = ""
    st.session_state.expense_amount = 0


with st.expander("➕ Add an expense: write it your way, and the AI sorts it", expanded=True):
    if categorizer is None:
        st.info("Run `python train_categorizer.py` first to train the AI model.")
    else:
        if "expense_saved" in st.session_state:
            st.success("✅ " + st.session_state.pop("expense_saved"))

        description = st.text_input("What did you spend on?", key="expense_text",
                                    placeholder="e.g. bijuli bill tireko, Pathao delivery, staff lai talab")

        if description.strip():
            predicted = categorizer.predict([description])[0]
            confidence = categorizer.predict_proba([description]).max()

            if confidence >= 0.6:
                st.info(f"🤖 AI suggests: **{predicted}** ({confidence:.0%} sure)")
            else:
                st.warning(f"🤖 AI guess: **{predicted}**, but only {confidence:.0%} sure. "
                           "Please check the category below.")

            # The category box starts on the AI's suggestion, but the user can change it
            st.session_state.expense_category = predicted if st.session_state.get("last_text") != description \
                else st.session_state.get("expense_category", predicted)
            st.session_state.last_text = description

            col_a, col_b, col_c = st.columns(3)
            col_a.selectbox("Category", CATEGORIES, key="expense_category")
            col_b.number_input("Amount (Rs)", min_value=0, step=100, key="expense_amount")
            col_c.date_input("Date", value=min(date.today(), expenses["date"].max().date()), key="expense_date")

            st.button("💾 Save expense", type="primary", on_click=save_expense)
            if "expense_error" in st.session_state:
                st.error(st.session_state.pop("expense_error"))

        if st.session_state.new_expenses:
            st.caption(f"You've added {len(st.session_state.new_expenses)} expense(s) in this session. "
                       "They're included in the numbers below.")

# ---------- Key numbers ----------
total_sales = sales["revenue"].sum()
total_expenses = expenses["amount"].sum()
profit = total_sales - total_expenses
margin = (profit / total_sales * 100) if total_sales else 0

col1, col2, col3, col4 = st.columns(4)
col1.metric("💰 Total sales", npr(total_sales))
col2.metric("💸 Total expenses", npr(total_expenses))
col3.metric("📈 Profit", npr(profit))
col4.metric("🎯 Profit margin", f"{margin:.1f}%")

st.divider()


# ---------- Monthly sales vs expenses vs profit ----------
st.subheader("📊 Month by month")

monthly_sales = sales.groupby(sales["date"].dt.to_period("M"))["revenue"].sum()
monthly_expenses = expenses.groupby(expenses["date"].dt.to_period("M"))["amount"].sum()
monthly = pd.DataFrame({"Sales": monthly_sales, "Expenses": monthly_expenses}).fillna(0)
monthly["Profit"] = monthly["Sales"] - monthly["Expenses"]
monthly.index = monthly.index.to_timestamp()

chart_data = monthly.reset_index(names="Month").melt(id_vars="Month", var_name="Type", value_name="Rupees")
fig = px.bar(chart_data[chart_data["Type"] != "Profit"], x="Month", y="Rupees", color="Type",
             barmode="group", color_discrete_map={"Sales": GREEN, "Expenses": RED})
fig.add_scatter(x=monthly.index, y=monthly["Profit"], mode="lines+markers", name="Profit",
                line=dict(color=BLUE, width=3))
fig.update_layout(height=420, legend_title_text="", yaxis_title="Rupees (Rs)", xaxis_title="")
st.plotly_chart(fig, width="stretch")

if not monthly.empty:
    best_month = monthly["Sales"].idxmax()
    st.caption(f"Best month for sales: **{best_month:%B %Y}** ({npr(monthly['Sales'].max())}). "
               "Festival months like Dashain and Tihar usually stand out.")

st.divider()


# ---------- Products and expenses side by side ----------
left, right = st.columns(2)

with left:
    st.subheader("🏆 Best-selling products")
    top_products = (sales.groupby("product")
                    .agg(units=("quantity", "sum"), revenue=("revenue", "sum"))
                    .sort_values("revenue", ascending=True)
                    .tail(8))
    fig = px.bar(top_products, x="revenue", y=top_products.index, orientation="h",
                 color_discrete_sequence=[GREEN], text=top_products["units"].astype(str) + " sold")
    fig.update_layout(height=380, xaxis_title="Sales (Rs)", yaxis_title="")
    st.plotly_chart(fig, width="stretch")

with right:
    st.subheader("💸 Where the money goes")
    by_category = expenses.groupby("category")["amount"].sum().sort_values(ascending=True)
    fig = px.bar(by_category, x="amount", y=by_category.index, orientation="h",
                 color_discrete_sequence=[RED])
    fig.update_layout(height=380, xaxis_title="Expenses (Rs)", yaxis_title="")
    st.plotly_chart(fig, width="stretch")

st.divider()


# ---------- Inventory: what's in stock ----------
def stock_status(as_of):
    """Work out, for every product: units in stock, recent sales, days left and a status."""
    bought = all_purchases[all_purchases["date"] <= as_of].groupby("product")["quantity"].sum()
    sold = all_sales[all_sales["date"] <= as_of].groupby("product")["quantity"].sum()
    recent = all_sales[(all_sales["date"] > as_of - pd.Timedelta(days=30)) & (all_sales["date"] <= as_of)]
    sold_30 = recent.groupby("product")["quantity"].sum()
    last_sold = all_sales[all_sales["date"] <= as_of].groupby("product")["date"].max()
    cost = all_purchases.groupby("product")["unit_cost"].last()

    table = pd.DataFrame({"In stock": bought.sub(sold, fill_value=0), "Sold (last 30 days)": sold_30})
    table = table.fillna(0).astype(int)
    table["Days of stock left"] = [
        (stock / (s30 / 30)) if s30 > 0 else None
        for stock, s30 in zip(table["In stock"], table["Sold (last 30 days)"])
    ]
    table["Stock value"] = table["In stock"] * cost.reindex(table.index).fillna(0)
    table["Last sold"] = last_sold.reindex(table.index).dt.date

    def status(row):
        if row["In stock"] <= 0:
            return "🔴 Out of stock"
        if row["Sold (last 30 days)"] == 0:
            return "⚫ Not selling"
        if row["Days of stock left"] < 10:
            return "🟠 Low: reorder"
        if row["Days of stock left"] > 90:
            return "🔵 Too much stock"
        return "🟢 Good"

    table["Status"] = table.apply(status, axis=1)
    order = {"🔴 Out of stock": 0, "🟠 Low: reorder": 1, "⚫ Not selling": 2, "🔵 Too much stock": 3, "🟢 Good": 4}
    return table.sort_values("Status", key=lambda col: col.map(order))


st.subheader("📋 Inventory: what's in stock")
st.caption(f"Stock as of **{end:%d %B %Y}** (the end of the chosen period).")
inventory = stock_status(end)

counts = inventory["Status"].value_counts()
stuck = inventory[inventory["Status"].isin(["⚫ Not selling", "🔵 Too much stock"])]["Stock value"].sum()
i1, i2, i3, i4 = st.columns(4)
i1.metric("🔴 Out of stock", counts.get("🔴 Out of stock", 0))
i2.metric("🟠 Need reorder", counts.get("🟠 Low: reorder", 0))
i3.metric("⚫🔵 Slow or not selling", counts.get("⚫ Not selling", 0) + counts.get("🔵 Too much stock", 0))
i4.metric("💰 Money stuck in slow stock", npr(stuck))

display = inventory.reset_index(names="Product")
display["Days of stock left"] = display["Days of stock left"].apply(
    lambda d: "–" if pd.isna(d) else f"{d:.0f} days")
display["Stock value"] = display["Stock value"].apply(npr)
st.dataframe(display[["Status", "Product", "In stock", "Sold (last 30 days)", "Days of stock left",
                      "Stock value", "Last sold"]],
             width="stretch", hide_index=True)

# Plain-language advice
advice = []
for product, row in inventory.iterrows():
    if row["Status"] == "🔴 Out of stock":
        advice.append(f"🔴 **{product}** is sold out. Customers can't buy it, so you're losing sales. Order more now.")
    elif row["Status"] == "🟠 Low: reorder":
        advice.append(f"🟠 **{product}** will run out in about {row['Days of stock left']:.0f} days. Reorder soon.")
    elif row["Status"] == "⚫ Not selling":
        advice.append(f"⚫ **{product}**: {row['In stock']} units haven't sold in 30 days. "
                      "Consider a discount or bundle offer, and stop ordering it.")
    elif row["Status"] == "🔵 Too much stock":
        advice.append(f"🔵 **{product}**: enough stock for about {row['Days of stock left']:.0f} days. "
                      "Don't reorder; a small discount could free up the money.")
if advice:
    with st.expander("💡 What should I do?", expanded=True):
        for line in advice:
            st.markdown(line)

st.divider()


# ---------- Forecast: the next 4 weeks ----------
# Nepali festivals follow the lunar calendar, so their dates move every year.
# Shopping starts a few days before, so each window begins 5 days early.
# Dates are approximate. Add next year's dates here when they are announced.
FESTIVALS = [
    ("Dashain", "2025-09-17", "2025-10-02"),
    ("Tihar", "2025-10-13", "2025-10-23"),
    ("Nepali New Year", "2026-04-05", "2026-04-14"),
    ("Dashain", "2026-10-06", "2026-10-21"),
    ("Tihar", "2026-11-02", "2026-11-11"),
]


def festival_in_week(week_end):
    """Return the festival name if any festival day falls in the week ending on week_end."""
    week_start = week_end - pd.Timedelta(days=6)
    for name, first, last in FESTIVALS:
        if pd.Timestamp(first) <= week_end and pd.Timestamp(last) >= week_start:
            return name
    return None


def normal_baseline(weekly, weeks=8):
    """Typical weekly sales: the median of the most recent normal (non-festival) weeks."""
    normal = [value for week, value in weekly.items() if not festival_in_week(week)]
    return pd.Series(normal[-weeks:]).median() if normal else weekly.iloc[-weeks:].median()


def festival_boost(weekly):
    """How much higher sales are in festival weeks than in the normal weeks just before them."""
    ratios = []
    for i, (week, value) in enumerate(weekly.items()):
        if festival_in_week(week) and i >= 8:
            baseline = normal_baseline(weekly.iloc[:i])
            if baseline:
                ratios.append(value / baseline)
    return sum(ratios) / len(ratios) if ratios else 1.0


def festival_forecast(weekly, weeks_ahead):
    """Forecast = recent normal sales x festival boost (only in weeks with a festival)."""
    baseline = normal_baseline(weekly)
    boost = festival_boost(weekly)
    future_weeks = pd.date_range(weekly.index[-1] + pd.Timedelta(weeks=1), periods=weeks_ahead, freq="W")
    values = [baseline * (boost if festival_in_week(week) else 1.0) for week in future_weeks]
    return pd.Series(values, index=future_weeks), boost


def backtest_error(weekly, test_weeks=12):
    """Hide each of the last weeks, forecast it from the weeks before it, and measure the average error."""
    errors = []
    for i in range(len(weekly) - test_weeks, len(weekly)):
        predicted, _ = festival_forecast(weekly.iloc[:i], 1)
        actual = weekly.iloc[i]
        if actual:
            errors.append(abs(predicted.iloc[0] - actual) / actual)
    return sum(errors) / len(errors) if errors else None


st.subheader("🔮 Forecast: the next 4 weeks")
weekly_sales = all_sales.set_index("date")["revenue"].resample("W").sum()
if all_sales["date"].max() < weekly_sales.index[-1]:
    weekly_sales = weekly_sales.iloc[:-1]  # the last week isn't finished yet, so leave it out

if len(weekly_sales) < 20:
    st.info("The forecast needs at least 20 weeks of sales history.")
else:
    forecast, boost = festival_forecast(weekly_sales, 4)
    error = backtest_error(weekly_sales)
    last_4_weeks = weekly_sales.iloc[-4:].sum()

    f1, f2, f3 = st.columns(3)
    f1.metric("Expected sales, next 4 weeks", npr(forecast.sum()),
              f"{(forecast.sum() / last_4_weeks - 1) * 100:+.0f}% vs last 4 weeks")
    f2.metric("Festival weeks sell", f"{boost:.1f}× normal",
              help="Learned from the shop's own past festival weeks (Dashain, Tihar, New Year).")
    f3.metric("Typical forecast error", f"±{error:.0%}" if error is not None else "–",
              help="Tested by hiding each of the last 12 weeks and forecasting it from the weeks before.")

    fig = px.line(x=weekly_sales.index[-30:], y=weekly_sales.iloc[-30:], labels={"x": "", "y": "Weekly sales (Rs)"})
    fig.update_traces(line_color=GREEN, name="Actual sales", showlegend=True)
    fig.add_scatter(x=[weekly_sales.index[-1], *forecast.index], y=[weekly_sales.iloc[-1], *forecast.values],
                    mode="lines+markers", name="Forecast", line=dict(color=BLUE, dash="dash", width=3))
    fig.update_layout(height=360, legend_title_text="")
    st.plotly_chart(fig, width="stretch")
    upcoming = [f"{festival_in_week(week)} (week of {week - pd.Timedelta(days=6):%d %b})"
                for week in forecast.index if festival_in_week(week)]
    st.caption("Method: recent normal weekly sales × a festival boost learned from past Dashain, Tihar and "
               "New Year weeks. Nepali festival dates move every year, so the forecast uses a festival calendar. "
               + (f"Festivals in the next 4 weeks: {', '.join(upcoming)}." if upcoming
                  else "No festivals in the next 4 weeks."))

    # ----- Suggested order, product by product -----
    st.markdown("#### 🛒 Suggested order for the next 4 weeks")
    stock_now = stock_status(all_sales["date"].max())
    season_factor = forecast.sum() / last_4_weeks if last_4_weeks else 1.0
    suggestions = []
    for product, row in stock_now.iterrows():
        if row["Status"] == "⚫ Not selling":
            continue
        expected_units = row["Sold (last 30 days)"] / 30 * 28 * season_factor
        to_order = int(max(0, round((expected_units - row["In stock"]) / 10) * 10))
        if row["Status"] == "🔴 Out of stock" and to_order == 0:
            to_order = 10
        if to_order > 0:
            suggestions.append({"Product": product, "In stock": row["In stock"],
                                "Expected to sell (4 weeks)": round(expected_units), "Suggested order": to_order})
    if suggestions:
        st.dataframe(pd.DataFrame(suggestions).sort_values("Suggested order", ascending=False),
                     width="stretch", hide_index=True)
        st.caption("Expected sales use each product's last 30 days, adjusted for the season ahead. "
                   "Products that aren't selling are left out on purpose.")
    else:
        st.success("You have enough stock for the next 4 weeks. No order needed.")

st.divider()


# ---------- Stock purchases ----------
def save_purchase():
    """Save a stock purchase (product, quantity, cost), then clear the form."""
    if st.session_state.purchase_qty <= 0 or st.session_state.purchase_cost <= 0:
        st.session_state.purchase_error = "Please enter the quantity and the cost per unit."
        return
    quantity = int(st.session_state.purchase_qty)
    unit_cost = float(st.session_state.purchase_cost)
    product = st.session_state.purchase_product
    when = pd.Timestamp(st.session_state.purchase_date)
    st.session_state.new_purchases.append({
        "date": when, "product": product, "quantity": quantity, "unit_cost": unit_cost,
        "total_cost": quantity * unit_cost, "supplier": st.session_state.purchase_supplier or "Not given",
    })
    # A stock purchase is also money going out, so it's added to expenses too
    st.session_state.new_expenses.append({
        "date": when, "description": f"Stock: {quantity} x {product}",
        "amount": quantity * unit_cost, "category": "Stock",
    })
    st.session_state.purchase_saved = f"Saved: {quantity} x {product} ({npr(quantity * unit_cost)})"
    st.session_state.purchase_qty = 0
    st.session_state.purchase_supplier = ""


st.subheader("📦 Stock purchases")
period_purchases = purchases[(purchases["date"] >= start) & (purchases["date"] <= end)]
total_stock = period_purchases["total_cost"].sum()

p1, p2, p3 = st.columns(3)
p1.metric("Spent on stock", npr(total_stock))
p2.metric("Units bought", f"{int(period_purchases['quantity'].sum()):,}")
p3.metric("Stock cost as % of sales", f"{(total_stock / total_sales * 100) if total_sales else 0:.0f}%")

with st.expander("➕ Record a stock purchase"):
    if "purchase_saved" in st.session_state:
        st.success("✅ " + st.session_state.pop("purchase_saved"))
    product_list = sorted(all_purchases["product"].unique())
    latest_cost = all_purchases.groupby("product")["unit_cost"].last()

    def fill_cost():
        """When a product is chosen, fill in the cost it was last bought at."""
        st.session_state.purchase_cost = float(latest_cost[st.session_state.purchase_product])

    if "purchase_cost" not in st.session_state:
        st.session_state.purchase_product = product_list[0]
        fill_cost()

    c1, c2 = st.columns(2)
    c1.selectbox("Product", product_list, key="purchase_product", on_change=fill_cost)
    c2.text_input("Supplier (optional)", key="purchase_supplier", placeholder="e.g. China supplier")
    c3, c4, c5 = st.columns(3)
    c3.number_input("Quantity", min_value=0, step=10, key="purchase_qty")
    c4.number_input("Cost per unit (Rs)", min_value=0.0, step=10.0, key="purchase_cost")
    c5.date_input("Date", value=min(date.today(), all_sales["date"].max().date()), key="purchase_date")
    if st.session_state.get("purchase_qty", 0) and st.session_state.get("purchase_cost", 0):
        st.caption(f"Total: **{npr(st.session_state.purchase_qty * st.session_state.purchase_cost)}**")
    st.button("💾 Save purchase", type="primary", on_click=save_purchase)
    if "purchase_error" in st.session_state:
        st.error(st.session_state.pop("purchase_error"))

# Stock bought vs sales, month by month
monthly_stock = period_purchases.groupby(period_purchases["date"].dt.to_period("M"))["total_cost"].sum()
stock_vs_sales = pd.DataFrame({"Sales": monthly_sales, "Stock bought": monthly_stock}).fillna(0)
stock_vs_sales.index = stock_vs_sales.index.to_timestamp()
fig = px.bar(stock_vs_sales.reset_index(names="Month").melt(id_vars="Month", var_name="Type", value_name="Rupees"),
             x="Month", y="Rupees", color="Type", barmode="group",
             color_discrete_map={"Sales": GREEN, "Stock bought": "#B8860B"})
fig.update_layout(height=360, legend_title_text="", yaxis_title="Rupees (Rs)", xaxis_title="")
st.plotly_chart(fig, width="stretch")
st.caption("Shops usually buy more stock just before busy months like Dashain and Tihar.")

st.dataframe(period_purchases.sort_values("date", ascending=False)
             [["date", "product", "quantity", "unit_cost", "total_cost", "supplier"]],
             width="stretch", hide_index=True, height=240)

st.divider()


# ---------- Payment methods ----------
st.subheader("📱 How customers pay")
payments = sales.groupby("payment")["revenue"].sum().sort_values(ascending=False)
pay_columns = st.columns(len(payments))
for column, (method, amount) in zip(pay_columns, payments.items()):
    share = amount / total_sales * 100 if total_sales else 0
    column.metric(method, npr(amount), f"{share:.0f}% of sales", delta_color="off")

st.divider()


# ---------- Recent records ----------
st.subheader("🧾 Latest records")
tab_sales, tab_expenses = st.tabs(["Sales", "Expenses"])
with tab_sales:
    st.dataframe(sales.sort_values("date", ascending=False).head(50),
                 width="stretch", hide_index=True)
with tab_expenses:
    st.dataframe(expenses.sort_values("date", ascending=False).head(50),
                 width="stretch", hide_index=True)

import io
import os
from datetime import date

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# =====================================================================
# SETUP
# =====================================================================
st.set_page_config(page_title="HisabKitab", page_icon="🧾", layout="wide")

GREEN = "#2E7D5B"   # sales / money in
RED = "#C2553D"     # expenses / money out
BLUE = "#2F5D8C"    # profit / forecast
GOLD = "#B8860B"    # stock

CATEGORIES = ["Rent", "Salary", "Stock", "Utilities", "Transport", "Marketing", "Supplies", "Miscellaneous"]

# The menu: (page id, label, Nepali name)
PAGES = [
    ("home", "🏠 Home", "गृहपृष्ठ"),
    ("sales", "💰 Sales", "बिक्री"),
    ("expenses", "💸 Expenses", "खर्च"),
    ("stock", "📦 Stock", "स्टक"),
    ("forecast", "🔮 Next month", "अर्को महिना"),
    ("reports", "📊 Reports", "रिपोर्ट"),
    ("data", "📥 My data", "मेरो डाटा"),
]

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

# Bigger, card-like menu buttons
st.markdown("""
<style>
[class*="st-key-menu_"] button { min-height: 58px; justify-content: flex-start; border-radius: 12px; }
[class*="st-key-menu_"] button p { font-size: 17px; font-weight: 600; }
[class*="st-key-go_"] button { min-height: 70px; border-radius: 14px; }
[class*="st-key-go_"] button p { font-size: 17px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# HELPERS
# =====================================================================
def npr(amount):
    """Format a number the Nepali way, e.g. 623450 -> 'Rs 6,23,450'."""
    amount = int(round(amount))
    sign = "-" if amount < 0 else ""
    digits = str(abs(amount))
    if len(digits) > 3:
        last_three = digits[-3:]
        rest = digits[:-3]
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


def go_to(page):
    st.session_state.page = page


def page_header(title, nepali, description):
    st.title(title)
    st.caption(nepali)
    st.write(description)
    st.divider()


def choose_period(key):
    """A simple period picker. Returns (start, end) dates."""
    choice = st.radio("Show", ["This month", "Last 3 months", "Last 12 months", "All time"],
                      horizontal=True, key=key, label_visibility="collapsed")
    end = last_day
    this_month = end.replace(day=1)
    if choice == "This month":
        start = this_month
    elif choice == "Last 3 months":
        start = this_month - pd.DateOffset(months=2)
    elif choice == "Last 12 months":
        start = this_month - pd.DateOffset(months=11)
    else:
        start = first_day
    return pd.Timestamp(start).normalize(), end


def between(table, start, end):
    return table[(table["date"] >= start) & (table["date"] <= end)]


# =====================================================================
# DATA
# =====================================================================
categorizer = load_categorizer()


# ---------- Reading a shop's own Excel file ----------
REQUIRED = {
    "Sales": ["date", "product", "quantity", "unit_price"],
    "Expenses": ["date", "description", "amount"],
    "Stock purchases": ["date", "product", "quantity", "unit_cost"],
}


def read_shop_excel(file):
    """Read and check an uploaded Excel file. Returns (sales, expenses, purchases, notes, problems)."""
    notes, problems = [], []
    try:
        sheets = pd.read_excel(file, sheet_name=None)
    except Exception:
        return None, None, None, notes, ["This doesn't look like an Excel file (.xlsx). Please use the template."]

    # Accept sheet and column names in any capitalization, with spaces or underscores
    sheets = {name.strip().lower(): table for name, table in sheets.items()}
    tables = {}
    for sheet, columns in REQUIRED.items():
        table = sheets.get(sheet.lower())
        if table is None:
            if sheet == "Stock purchases":
                notes.append("No 'Stock purchases' sheet, so the Stock and order pages will be limited.")
                tables[sheet] = None
                continue
            problems.append(f"The sheet **{sheet}** is missing.")
            continue
        table = table.dropna(how="all")
        table.columns = [str(c).strip().lower().replace(" ", "_") for c in table.columns]
        missing = [c for c in columns if c not in table.columns]
        if missing:
            problems.append(f"Sheet **{sheet}** is missing these columns: {', '.join(missing)}.")
            continue
        bad_dates = pd.to_datetime(table["date"], errors="coerce").isna().sum()
        if bad_dates:
            notes.append(f"{bad_dates} row(s) in **{sheet}** had an unreadable date and were skipped.")
        table["date"] = pd.to_datetime(table["date"], errors="coerce")
        table = table.dropna(subset=["date"])
        tables[sheet] = table

    if problems:
        return None, None, None, notes, problems

    sales = tables["Sales"]
    sales["quantity"] = pd.to_numeric(sales["quantity"], errors="coerce").fillna(0)
    sales["unit_price"] = pd.to_numeric(sales["unit_price"], errors="coerce").fillna(0)
    sales["revenue"] = sales["quantity"] * sales["unit_price"]
    if "payment" not in sales.columns:
        sales["payment"] = "Not recorded"
    sales["payment"] = sales["payment"].fillna("Not recorded")
    if "invoice" not in sales.columns:
        sales["invoice"] = [f"ROW-{i + 1}" for i in range(len(sales))]

    expenses = tables["Expenses"]
    expenses["amount"] = pd.to_numeric(expenses["amount"], errors="coerce").fillna(0)
    if "category" not in expenses.columns:
        expenses["category"] = None
    empty = expenses["category"].isna() | (expenses["category"].astype(str).str.strip() == "")
    if empty.any():
        if categorizer is not None:
            expenses.loc[empty, "category"] = categorizer.predict(expenses.loc[empty, "description"].astype(str))
            notes.append(f"🤖 The AI filled in the category for {int(empty.sum())} expense(s). "
                         "Check them on the Expenses page.")
        else:
            expenses.loc[empty, "category"] = "Miscellaneous"

    purchases = tables["Stock purchases"]
    if purchases is not None:
        purchases["quantity"] = pd.to_numeric(purchases["quantity"], errors="coerce").fillna(0)
        purchases["unit_cost"] = pd.to_numeric(purchases["unit_cost"], errors="coerce").fillna(0)
        purchases["total_cost"] = purchases["quantity"] * purchases["unit_cost"]
        if "supplier" not in purchases.columns:
            purchases["supplier"] = "Not given"
    else:
        purchases = pd.DataFrame(columns=["date", "product", "quantity", "unit_cost", "total_cost", "supplier"])
        purchases["date"] = pd.to_datetime(purchases["date"])

    if len(sales) == 0:
        return None, None, None, notes, ["The **Sales** sheet has no rows with data."]
    return sales, expenses, purchases, notes, []


def to_excel(sales, expenses, purchases):
    """Put the shop's data into one Excel file (three sheets) for download."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        out_sales = sales.copy()
        out_sales["date"] = out_sales["date"].dt.date
        out_sales[["date", "invoice", "product", "quantity", "unit_price", "payment"]].to_excel(
            writer, sheet_name="Sales", index=False)
        out_expenses = expenses.copy()
        out_expenses["date"] = out_expenses["date"].dt.date
        out_expenses[["date", "description", "amount", "category"]].to_excel(
            writer, sheet_name="Expenses", index=False)
        out_purchases = purchases.copy()
        out_purchases["date"] = pd.to_datetime(out_purchases["date"]).dt.date
        out_purchases[["date", "product", "quantity", "unit_cost", "supplier"]].to_excel(
            writer, sheet_name="Stock purchases", index=False)
    return buffer.getvalue()


def template_excel():
    """An empty template with example rows, so shopkeepers know what to fill in."""
    example_sales = pd.DataFrame({
        "date": ["2026-11-01", "2026-11-01"], "invoice": ["101", "102"],
        "product": ["iPhone 15 Case", "Tempered Glass"], "quantity": [1, 2],
        "unit_price": [950, 400], "payment": ["eSewa", "Cash"]})
    example_expenses = pd.DataFrame({
        "date": ["2026-11-01", "2026-11-02"], "description": ["Shop rent", "bijuli bill tireko"],
        "amount": [35000, 3200], "category": ["Rent", ""]})
    example_purchases = pd.DataFrame({
        "date": ["2026-11-05"], "product": ["iPhone 15 Case"], "quantity": [100],
        "unit_cost": [430], "supplier": ["China supplier"]})
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        example_sales.to_excel(writer, sheet_name="Sales", index=False)
        example_expenses.to_excel(writer, sheet_name="Expenses", index=False)
        example_purchases.to_excel(writer, sheet_name="Stock purchases", index=False)
    return buffer.getvalue()


# ---------- Which data to show: the shop's own, or the sample ----------
if "my_data" in st.session_state:
    sales, expenses, purchases = (table.copy() for table in st.session_state.my_data)
    data_label = f"Showing **your data** ({st.session_state.my_data_name})."
else:
    sales, expenses, purchases = load_sample_data()
    data_label = "Showing **sample data** for a made-up phone-case shop in Kathmandu."
has_purchases = len(purchases) > 0

# Things the user adds are remembered while the page is open
for key in ["new_expenses", "new_purchases"]:
    if key not in st.session_state:
        st.session_state[key] = []
if st.session_state.new_expenses:
    expenses = pd.concat([expenses, pd.DataFrame(st.session_state.new_expenses)], ignore_index=True)
if st.session_state.new_purchases:
    purchases = pd.concat([purchases, pd.DataFrame(st.session_state.new_purchases)], ignore_index=True)

# The period the data covers, using every kind of record (not just sales)
first_day = min(sales["date"].min(), expenses["date"].min())
last_day = max(sales["date"].max(), expenses["date"].max(),
               purchases["date"].max() if has_purchases else sales["date"].max())

if "page" not in st.session_state:
    st.session_state.page = "home"


# =====================================================================
# CALCULATIONS (used by several pages)
# =====================================================================
def stock_status(as_of):
    """For every product: units in stock, recent sales, days left, value and a status."""
    bought = purchases[purchases["date"] <= as_of].groupby("product")["quantity"].sum()
    sold = sales[sales["date"] <= as_of].groupby("product")["quantity"].sum()
    recent = sales[(sales["date"] > as_of - pd.Timedelta(days=30)) & (sales["date"] <= as_of)]
    sold_30 = recent.groupby("product")["quantity"].sum()
    last_sold = sales[sales["date"] <= as_of].groupby("product")["date"].max()
    cost = purchases.groupby("product")["unit_cost"].last()

    table = pd.DataFrame({"In stock": bought.sub(sold, fill_value=0), "Sold (last 30 days)": sold_30})
    table = table.fillna(0).astype(int)
    table["Days of stock left"] = [
        (stock / (s30 / 30)) if s30 > 0 else None
        for stock, s30 in zip(table["In stock"], table["Sold (last 30 days)"])
    ]
    table["Stock value"] = table["In stock"] * cost.reindex(table.index).fillna(0)
    table["Last sold"] = last_sold.reindex(table.index).dt.date

    def status(row):
        if row["In stock"] < 0:
            return "❔ Check records"
        if row["In stock"] == 0:
            return "🔴 Out of stock"
        if row["Sold (last 30 days)"] == 0:
            return "⚫ Not selling"
        if row["Days of stock left"] < 10:
            return "🟠 Low: reorder"
        if row["Days of stock left"] > 90:
            return "🔵 Too much stock"
        return "🟢 Good"

    table["Status"] = table.apply(status, axis=1)
    order = {"🔴 Out of stock": 0, "❔ Check records": 1, "🟠 Low: reorder": 2, "⚫ Not selling": 3,
             "🔵 Too much stock": 4, "🟢 Good": 5}
    return table.sort_values("Status", key=lambda col: col.map(order))


def stock_advice(inventory):
    lines = []
    for product, row in inventory.iterrows():
        if row["Status"] == "❔ Check records":
            lines.append(f"❔ **{product}**: more units were sold than bought ({-row['In stock']} extra). "
                         "Some stock purchases may be missing from your records.")
        elif row["Status"] == "🔴 Out of stock":
            lines.append(f"🔴 **{product}** is sold out. Customers can't buy it, so you're losing sales. Order more now.")
        elif row["Status"] == "🟠 Low: reorder":
            lines.append(f"🟠 **{product}** will run out in about {row['Days of stock left']:.0f} days. Reorder soon.")
        elif row["Status"] == "⚫ Not selling":
            lines.append(f"⚫ **{product}**: {row['In stock']} units haven't sold in 30 days. "
                         "Try a discount or bundle offer, and stop ordering it.")
        elif row["Status"] == "🔵 Too much stock":
            lines.append(f"🔵 **{product}**: enough stock for about {row['Days of stock left']:.0f} days. "
                         "Don't reorder yet.")
    return lines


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


def weekly_sales():
    weekly = sales.set_index("date")["revenue"].resample("W").sum()
    if last_day < weekly.index[-1]:
        weekly = weekly.iloc[:-1]  # the last week isn't finished yet, so leave it out
    return weekly


# =====================================================================
# SIDEBAR MENU
# =====================================================================
with st.sidebar:
    st.markdown("## 🧾 HisabKitab")
    st.caption("हिसाबकिताब · Smart accounts for your shop")
    st.write("")
    for page_id, label, nepali in PAGES:
        st.button(f"{label}  ·  {nepali}", key="menu_" + page_id, width="stretch",
                  type="primary" if st.session_state.page == page_id else "secondary",
                  on_click=go_to, args=(page_id,))
    st.write("")
    st.info(data_label)


# =====================================================================
# PAGE: HOME
# =====================================================================
def npr_short(amount):
    """Short amounts the way shopkeepers say them, e.g. 804550 -> 'Rs 8.05 lakh'."""
    if abs(amount) >= 10_000_000:
        return f"Rs {amount / 10_000_000:.2f} crore"
    if abs(amount) >= 100_000:
        return f"Rs {amount / 100_000:.2f} lakh"
    return npr(amount)


def card(title, nepali, value, note, colour, background, big=True):
    """A coloured box with a title, a big number and a small note."""
    size = "34px" if big else "26px"
    return f"""
    <div style="background:{background}; border-left:6px solid {colour}; border-radius:14px;
                padding:16px 20px; margin-bottom:12px;">
      <div style="font-size:15px; font-weight:600; color:{colour};">{title}
        <span style="font-weight:400; opacity:0.8;">· {nepali}</span></div>
      <div style="font-size:{size}; font-weight:700; color:#1f2a24; margin:4px 0;">{value}</div>
      <div style="font-size:14px; color:#4a554f;">{note}</div>
    </div>"""


def page_home():
    today = last_day.normalize()
    st.title("HisabKitab")
    st.markdown(f"#### Namaste! 🙏 &nbsp; Today is **{today:%A, %d %B %Y}**")
    st.write("")

    # ----- Today -----
    st.markdown("### 📅 Today · आज")
    today_sales = sales[sales["date"] == today]
    today_spent = expenses[expenses["date"] == today]["amount"].sum()
    last_30 = between(sales, today - pd.Timedelta(days=30), today - pd.Timedelta(days=1))
    usual_day = last_30.groupby("date")["revenue"].sum().mean() if len(last_30) else 0
    sold = today_sales["revenue"].sum()
    if usual_day:
        compare = sold / usual_day - 1
        sales_note = (f"{today_sales['invoice'].nunique()} bills · "
                      + (f"▲ {compare:.0%} more than a usual day" if compare >= 0.05 else
                         f"▼ {-compare:.0%} less than a usual day" if compare <= -0.05 else
                         "about the same as a usual day"))
    else:
        sales_note = f"{today_sales['invoice'].nunique()} bills"

    a, b = st.columns(2)
    a.markdown(card("💰 Sold today", "आजको बिक्री", npr(sold), sales_note, GREEN, "#E8F4EE"),
               unsafe_allow_html=True)
    b.markdown(card("💸 Spent today", "आजको खर्च", npr(today_spent),
                    "rent, salary, stock, bills and more", RED, "#FBECE8"),
               unsafe_allow_html=True)

    # ----- This month -----
    st.markdown(f"### 🗓️ This month · यो महिना &nbsp;<span style='font-size:15px; font-weight:400;'>"
                f"({today:%B %Y})</span>", unsafe_allow_html=True)
    month_start = today.replace(day=1)
    month_sales = between(sales, month_start, today)["revenue"].sum()
    month_spent = between(expenses, month_start, today)["amount"].sum()
    profit = month_sales - month_spent
    c1, c2, c3 = st.columns(3)
    c1.markdown(card("Sales", "बिक्री", npr_short(month_sales), npr(month_sales), GREEN, "#F1F8F4", big=False),
                unsafe_allow_html=True)
    c2.markdown(card("Expenses", "खर्च", npr_short(month_spent), npr(month_spent), RED, "#FCF3F1", big=False),
                unsafe_allow_html=True)
    profit_note = "🎉 You made a profit" if profit >= 0 else "⚠️ You spent more than you earned"
    c3.markdown(card("Profit", "नाफा", npr_short(profit), profit_note, BLUE, "#EEF3F9", big=False),
                unsafe_allow_html=True)

    # ----- Short alerts -----
    st.markdown("### ⚠️ Look at this · ध्यान दिनुहोस्")
    alerts = []
    if has_purchases:
        short = {"🔴 Out of stock": "sold out", "🟠 Low: reorder": "running low",
                 "⚫ Not selling": "not selling", "🔵 Too much stock": "too much stock",
                 "❔ Check records": "check your records"}
        inventory = stock_status(today)
        for product, row in inventory.iterrows():
            if row["Status"] in short:
                alerts.append(f"{row['Status'].split()[0]} **{product}**: {short[row['Status']]}")
    if alerts:
        for line in alerts[:4]:
            st.markdown(line)
        st.button("See all stock →", key="see_all_stock", on_click=go_to, args=("stock",))
    else:
        st.success("✅ All good. Nothing needs your attention today.")

    # ----- Big action buttons -----
    st.write("")
    st.markdown("### 👉 What do you want to do? · के गर्ने?")
    x, y, z = st.columns(3)
    x.button("➕ Add expense · खर्च थप्नुहोस्", key="go_expenses", width="stretch",
             on_click=go_to, args=("expenses",))
    y.button("📦 Check stock · स्टक हेर्नुहोस्", key="go_stock", width="stretch",
             on_click=go_to, args=("stock",))
    z.button("🛒 What to order · के मगाउने?", key="go_forecast", width="stretch",
             on_click=go_to, args=("forecast",))


# =====================================================================
# PAGE: SALES
# =====================================================================
def page_sales():
    page_header("💰 Sales", "बिक्री", "What you sold, what sells best, and how customers pay.")
    start, end = choose_period("sales_period")
    period_sales = between(sales, start, end)
    total = period_sales["revenue"].sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total sales", npr(total))
    c2.metric("Items sold", f"{int(period_sales['quantity'].sum()):,}")
    c3.metric("Number of bills", f"{period_sales['invoice'].nunique():,}")

    left, right = st.columns(2)
    with left:
        st.subheader("🏆 Best-selling products")
        top = (period_sales.groupby("product")
               .agg(units=("quantity", "sum"), revenue=("revenue", "sum"))
               .sort_values("revenue").tail(8))
        fig = px.bar(top, x="revenue", y=top.index, orientation="h", color_discrete_sequence=[GREEN],
                     text=top["units"].astype(str) + " sold")
        fig.update_layout(height=380, xaxis_title="Sales (Rs)", yaxis_title="")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("📱 How customers pay")
        payments = period_sales.groupby("payment")["revenue"].sum().sort_values(ascending=False)
        for method, amount in payments.items():
            share = amount / total * 100 if total else 0
            st.metric(method, npr(amount), f"{share:.0f}% of sales", delta_color="off")

    st.subheader("🧾 Sales list")
    st.dataframe(period_sales.sort_values("date", ascending=False), width="stretch", hide_index=True, height=300)


# =====================================================================
# PAGE: EXPENSES
# =====================================================================
def save_expense():
    """Save the expense from the form, then clear the form."""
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
    st.session_state.expense_text = ""
    st.session_state.expense_amount = 0


def page_expenses():
    page_header("💸 Expenses", "खर्च", "Add what you spent, and see where your money goes.")

    st.subheader("➕ Add an expense")
    if categorizer is None:
        st.info("Run `python train_categorizer.py` first to train the AI model.")
    else:
        if "expense_saved" in st.session_state:
            st.success("✅ " + st.session_state.pop("expense_saved"))
        description = st.text_input("What did you spend on? Write it your way, in English or Nepali.",
                                    key="expense_text",
                                    placeholder="e.g. bijuli bill tireko, Pathao delivery, staff lai talab")
        if description.strip():
            predicted = categorizer.predict([description])[0]
            confidence = categorizer.predict_proba([description]).max()
            if confidence >= 0.6:
                st.info(f"🤖 This looks like **{predicted}** ({confidence:.0%} sure). You can change it below.")
            else:
                st.warning(f"🤖 Maybe **{predicted}**, but I'm only {confidence:.0%} sure. Please choose the right one.")

            # The category starts on the AI's suggestion, but the user can change it
            if st.session_state.get("last_text") != description:
                st.session_state.expense_category = predicted
            st.session_state.last_text = description

            c1, c2, c3 = st.columns(3)
            c1.selectbox("Category", CATEGORIES, key="expense_category")
            c2.number_input("Amount (Rs)", min_value=0, step=100, key="expense_amount")
            c3.date_input("Date", value=min(date.today(), last_day.date()), key="expense_date")
            st.button("💾 Save expense", type="primary", on_click=save_expense)
            if "expense_error" in st.session_state:
                st.error(st.session_state.pop("expense_error"))

    st.divider()
    st.subheader("💸 Where the money goes")
    start, end = choose_period("expenses_period")
    period_expenses = between(expenses, start, end)
    st.metric("Total expenses", npr(period_expenses["amount"].sum()))
    by_category = period_expenses.groupby("category")["amount"].sum().sort_values()
    fig = px.bar(by_category, x="amount", y=by_category.index, orientation="h", color_discrete_sequence=[RED])
    fig.update_layout(height=360, xaxis_title="Expenses (Rs)", yaxis_title="")
    st.plotly_chart(fig, width="stretch")

    st.subheader("🧾 Expense list")
    st.dataframe(period_expenses.sort_values("date", ascending=False), width="stretch", hide_index=True, height=300)


# =====================================================================
# PAGE: STOCK
# =====================================================================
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


def page_stock():
    page_header("📦 Stock", "स्टक", "What's in your shop, what's finished, and what isn't selling.")
    if not has_purchases:
        st.info("To see your stock, add a **Stock purchases** sheet to your Excel file (see the 📥 My data page).")
        return
    inventory = stock_status(last_day)
    counts = inventory["Status"].value_counts()
    stuck = inventory[inventory["Status"].isin(["⚫ Not selling", "🔵 Too much stock"])]["Stock value"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🔴 Out of stock", counts.get("🔴 Out of stock", 0))
    c2.metric("🟠 Need reorder", counts.get("🟠 Low: reorder", 0))
    c3.metric("⚫🔵 Slow or not selling", counts.get("⚫ Not selling", 0) + counts.get("🔵 Too much stock", 0))
    c4.metric("💰 Money stuck in slow stock", npr(stuck))

    advice = stock_advice(inventory)
    if advice:
        with st.container(border=True):
            st.markdown("**💡 What should I do?**")
            for line in advice:
                st.markdown(line)

    st.subheader("📋 All products")
    display = inventory.reset_index(names="Product")
    display["Days of stock left"] = display["Days of stock left"].apply(
        lambda d: "–" if pd.isna(d) else f"{d:.0f} days")
    display["Stock value"] = display["Stock value"].apply(npr)
    st.dataframe(display[["Status", "Product", "In stock", "Sold (last 30 days)", "Days of stock left",
                          "Stock value", "Last sold"]], width="stretch", hide_index=True)

    st.divider()
    st.subheader("➕ Record a stock purchase")
    if "purchase_saved" in st.session_state:
        st.success("✅ " + st.session_state.pop("purchase_saved"))
    product_list = sorted(purchases["product"].unique())
    latest_cost = purchases.groupby("product")["unit_cost"].last()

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
    c5.date_input("Date", value=min(date.today(), last_day.date()), key="purchase_date")
    if st.session_state.get("purchase_qty", 0) and st.session_state.get("purchase_cost", 0):
        st.caption(f"Total: **{npr(st.session_state.purchase_qty * st.session_state.purchase_cost)}**")
    st.button("💾 Save purchase", type="primary", on_click=save_purchase)
    if "purchase_error" in st.session_state:
        st.error(st.session_state.pop("purchase_error"))

    st.subheader("🧾 Purchase list")
    st.dataframe(purchases.sort_values("date", ascending=False)
                 [["date", "product", "quantity", "unit_cost", "total_cost", "supplier"]],
                 width="stretch", hide_index=True, height=260)


# =====================================================================
# PAGE: NEXT MONTH (forecast and what to order)
# =====================================================================
def page_forecast():
    page_header("🔮 Next month", "अर्को महिना", "How much you'll probably sell in the next 4 weeks, and what to order.")
    weekly = weekly_sales()
    if len(weekly) < 20:
        st.info("The forecast needs at least 20 weeks of sales history.")
        return

    forecast, boost = festival_forecast(weekly, 4)
    error = backtest_error(weekly)
    last_4_weeks = weekly.iloc[-4:].sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Expected sales, next 4 weeks", npr(forecast.sum()),
              f"{(forecast.sum() / last_4_weeks - 1) * 100:+.0f}% vs last 4 weeks")
    c2.metric("Festival weeks sell", f"{boost:.1f}× normal",
              help="Learned from the shop's own past festival weeks (Dashain, Tihar, New Year).")
    c3.metric("Usual forecast error", f"±{error:.0%}" if error is not None else "–",
              help="Tested by hiding each of the last 12 weeks and forecasting it from the weeks before.")

    upcoming = [f"{festival_in_week(week)} (week of {week - pd.Timedelta(days=6):%d %b})"
                for week in forecast.index if festival_in_week(week)]
    if upcoming:
        st.info("🎉 Festival coming: " + ", ".join(upcoming) + ". Expect more customers, so stock up early.")

    # ----- What to order -----
    st.subheader("🛒 What should I order?")
    if not has_purchases:
        st.info("Add a **Stock purchases** sheet to your Excel file to get order suggestions.")
        inventory = pd.DataFrame(columns=["Status", "Sold (last 30 days)", "In stock"])
    else:
        inventory = stock_status(last_day)
    season_factor = forecast.sum() / last_4_weeks if last_4_weeks else 1.0
    suggestions = []
    for product, row in inventory.iterrows():
        if row["Status"] in ("⚫ Not selling", "❔ Check records"):
            continue
        expected_units = row["Sold (last 30 days)"] / 30 * 28 * season_factor
        to_order = int(max(0, round((expected_units - row["In stock"]) / 10) * 10))
        if row["Status"] == "🔴 Out of stock" and to_order == 0:
            to_order = 10
        if to_order > 0:
            suggestions.append({"Product": product, "In stock": row["In stock"],
                                "Expected to sell (4 weeks)": round(expected_units), "Order this many": to_order})
    if not has_purchases:
        pass
    elif suggestions:
        st.dataframe(pd.DataFrame(suggestions).sort_values("Order this many", ascending=False),
                     width="stretch", hide_index=True)
        st.caption("Based on each product's last 30 days, adjusted for the weeks ahead. "
                   "Products that aren't selling are left out on purpose.")
    else:
        st.success("You have enough stock for the next 4 weeks. No order needed.")

    # ----- Chart -----
    st.subheader("📈 Weekly sales and forecast")
    fig = px.line(x=weekly.index[-30:], y=weekly.iloc[-30:], labels={"x": "", "y": "Weekly sales (Rs)"})
    fig.update_traces(line_color=GREEN, name="Actual sales", showlegend=True)
    fig.add_scatter(x=[weekly.index[-1], *forecast.index], y=[weekly.iloc[-1], *forecast.values],
                    mode="lines+markers", name="Forecast", line=dict(color=BLUE, dash="dash", width=3))
    fig.update_layout(height=360, legend_title_text="")
    st.plotly_chart(fig, width="stretch")
    st.caption("How it works: recent normal weekly sales × a festival boost learned from past Dashain, "
               "Tihar and New Year weeks. Nepali festival dates move every year, so it uses a festival calendar.")


# =====================================================================
# PAGE: REPORTS
# =====================================================================
def page_reports():
    page_header("📊 Reports", "रिपोर्ट", "Your shop's numbers for any period you choose.")
    period = st.date_input("Choose the period", (first_day.date(), last_day.date()),
                           min_value=first_day.date(), max_value=last_day.date())
    if len(period) != 2:
        st.stop()
    start, end = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    period_sales = between(sales, start, end)
    period_expenses = between(expenses, start, end)
    period_purchases = between(purchases, start, end)

    total_sales = period_sales["revenue"].sum()
    total_expenses = period_expenses["amount"].sum()
    profit = total_sales - total_expenses
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💰 Sales", npr(total_sales))
    c2.metric("💸 Expenses", npr(total_expenses))
    c3.metric("📈 Profit", npr(profit))
    c4.metric("🎯 Profit margin", f"{(profit / total_sales * 100) if total_sales else 0:.1f}%")

    st.subheader("📊 Month by month")
    monthly_sales = period_sales.groupby(period_sales["date"].dt.to_period("M"))["revenue"].sum()
    monthly_expenses = period_expenses.groupby(period_expenses["date"].dt.to_period("M"))["amount"].sum()
    monthly = pd.DataFrame({"Sales": monthly_sales, "Expenses": monthly_expenses}).fillna(0)
    monthly["Profit"] = monthly["Sales"] - monthly["Expenses"]
    monthly.index = monthly.index.to_timestamp()
    chart = monthly.reset_index(names="Month").melt(id_vars="Month", var_name="Type", value_name="Rupees")
    fig = px.bar(chart[chart["Type"] != "Profit"], x="Month", y="Rupees", color="Type", barmode="group",
                 color_discrete_map={"Sales": GREEN, "Expenses": RED})
    fig.add_scatter(x=monthly.index, y=monthly["Profit"], mode="lines+markers", name="Profit",
                    line=dict(color=BLUE, width=3))
    fig.update_layout(height=400, legend_title_text="", yaxis_title="Rupees (Rs)", xaxis_title="")
    st.plotly_chart(fig, width="stretch")
    if not monthly.empty:
        st.caption(f"Best month for sales: **{monthly['Sales'].idxmax():%B %Y}** ({npr(monthly['Sales'].max())}).")

    st.subheader("📦 Stock bought vs sales")
    monthly_stock = period_purchases.groupby(period_purchases["date"].dt.to_period("M"))["total_cost"].sum()
    stock_vs_sales = pd.DataFrame({"Sales": monthly_sales, "Stock bought": monthly_stock}).fillna(0)
    stock_vs_sales.index = stock_vs_sales.index.to_timestamp()
    fig = px.bar(stock_vs_sales.reset_index(names="Month").melt(id_vars="Month", var_name="Type",
                                                                 value_name="Rupees"),
                 x="Month", y="Rupees", color="Type", barmode="group",
                 color_discrete_map={"Sales": GREEN, "Stock bought": GOLD})
    fig.update_layout(height=360, legend_title_text="", yaxis_title="Rupees (Rs)", xaxis_title="")
    st.plotly_chart(fig, width="stretch")
    st.caption("Shops usually buy more stock just before busy months like Dashain and Tihar.")


# =====================================================================
# PAGE: MY DATA (upload and download)
# =====================================================================
def page_data():
    page_header("📥 My data", "मेरो डाटा", "Use your own shop's records, and save everything you add in the app.")

    st.subheader("1️⃣ Download the template")
    st.write("An Excel file with three sheets: **Sales**, **Expenses** and **Stock purchases**. "
             "Fill in your shop's records in the same columns. You can leave the expense **category** empty, "
             "and the AI will fill it in.")
    st.download_button("⬇️ Download template (Excel)", template_excel(), file_name="hisabkitab_template.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    st.subheader("2️⃣ Upload your file")
    uploaded = st.file_uploader("Choose your filled-in Excel file", type=["xlsx"])
    if uploaded is not None and st.button("📤 Use this file", type="primary"):
        my_sales, my_expenses, my_purchases, notes, problems = read_shop_excel(uploaded)
        if problems:
            for problem in problems:
                st.error(problem)
        else:
            st.session_state.my_data = (my_sales, my_expenses, my_purchases)
            st.session_state.my_data_name = uploaded.name
            st.session_state.new_expenses = []
            st.session_state.new_purchases = []
            st.session_state.upload_notes = notes + [
                f"✅ Loaded {len(my_sales)} sales, {len(my_expenses)} expenses and "
                f"{len(my_purchases)} stock purchases."]
            st.rerun()

    for note in st.session_state.pop("upload_notes", []):
        st.success(note) if note.startswith("✅") else st.info(note)

    if "my_data" in st.session_state:
        if st.button("↩️ Go back to the sample data"):
            for key in ["my_data", "my_data_name", "new_expenses", "new_purchases"]:
                st.session_state.pop(key, None)
            st.rerun()

    st.subheader("3️⃣ Save your work")
    st.write("Expenses and stock purchases you add in the app are kept only while this page is open. "
             "Download this file to keep them, and upload it next time to continue where you left off.")
    added = len(st.session_state.new_expenses) + len(st.session_state.new_purchases)
    if added:
        st.caption(f"Includes {added} item(s) you added in this session.")
    st.download_button("💾 Download all my data (Excel)", to_excel(sales, expenses, purchases),
                       file_name="hisabkitab_my_data.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# =====================================================================
# SHOW THE CHOSEN PAGE
# =====================================================================
{
    "home": page_home,
    "sales": page_sales,
    "expenses": page_expenses,
    "stock": page_stock,
    "forecast": page_forecast,
    "reports": page_reports,
    "data": page_data,
}[st.session_state.page]()

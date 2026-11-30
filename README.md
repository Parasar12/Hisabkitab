# 🧾 HisabKitab

**Smart accounts for small shops in Nepal.** HisabKitab (हिसाबकिताब) helps a shopkeeper see what came in, what went out, what's in stock, and what to order next, in simple pages with English and Nepali labels.

## Pages

| Page | What it does |
|---|---|
| 🏠 Home (गृहपृष्ठ) | This month's sales, expenses and profit, plus what needs attention |
| 💰 Sales (बिक्री) | Best-selling products, payment methods (cash, eSewa, Khalti, Fonepay), sales list |
| 💸 Expenses (खर्च) | Add an expense in your own words; a trained model picks the category |
| 📦 Stock (स्टक) | Stock status for every product: out of stock, reorder, too much, not selling |
| 🔮 Next month (अर्को महिना) | Festival-aware sales forecast and a suggested order list |
| 📊 Reports (रिपोर्ट) | Sales, expenses, profit and stock charts for any period |
| 📥 My data (मेरो डाटा) | Download an Excel template, upload your shop's own records (checked for problems, with missing expense categories filled in by the model), and download everything to keep your work |

## The machine learning

**Expense categorizer:** a TF-IDF (character n-grams) and logistic regression model that sorts expenses written in English or Romanized Nepali (for example "bijuli bill tireko" → Utilities) into 8 categories. Trained on 200 hand-written examples, it scores 78% on held-out test examples. When it's less than 60% sure, the app asks the user to check.

**Festival-aware forecast:** Dashain and Tihar follow the lunar calendar, so their dates move every year. A "same week last year" forecast was off by about 34% on the sample shop, because it compared festival weeks with normal weeks. The app instead uses recent normal sales × a festival boost learned from past festival weeks, with a festival calendar. That brought the error down to about 12% on 12 hidden weeks.

The forecasting approach was first tested on real retail data ([UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), CC BY 4.0) in `forecast_lab.py`, comparing it with a linear regression model and simple baselines.

## Data

The app starts with **sample data** for a made-up phone-case shop in Kathmandu (`generate_sample.py`). It is not real shop data. Any shop can switch to its own records on the 📥 My data page.

## Run it

```
pip install -r requirements.txt
python generate_sample.py
python train_categorizer.py
python -m streamlit run app.py
```

## Author

**Parasar Neupane**, BSc IT (Artificial Intelligence & Machine Learning), Bhaktapur, Nepal

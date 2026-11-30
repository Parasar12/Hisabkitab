"""
Trains a machine learning model that sorts shop expenses into categories,
for example "bijuli bill" -> Utilities, "Pathao delivery" -> Transport.

Run it:   python train_categorizer.py
It saves: models/expense_categorizer.joblib  (the trained model, used later by the app)
"""

import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

# ---------- 1. Training examples: (what the shopkeeper wrote, correct category) ----------
# Written in English, Romanized Nepali and a mix, with some typos, like real notes.
EXAMPLES = {
    "Rent": [
        "shop rent", "monthly rent paid", "ghar bhada", "pasal ko bhada", "rent for november",
        "landlord lai bhada diye", "bhada tireko", "shop rent new road", "rent payment",
        "kotha bhada", "advance rent 2 months", "rent baki tireko", "godown rent",
        "store room bhada", "rennt paid", "bhada (shop)", "rent to owner", "pasal bhada mangsir",
        "renewal of shop lease", "monthly bhada new road", "rent - shutter", "ghar bhet ko bhada",
        "bhada payment cash", "warehouse rent", "shop space rent",
    ],
    "Salary": [
        "staff salary", "salary sita", "ram ko talab", "talab diye", "monthly salary staff",
        "salary advance", "staff payment month end", "kaam garne bhai lai paisa", "talab baki",
        "salary for helper", "bonus for dashain", "dashain kharcha staff", "overtime payment",
        "part time staff pay", "salery for shop boy", "helper ko paisa", "staff ko talab",
        "wages for delivery boy", "commission for online orders staff", "talab november",
        "employee salary", "salary - online staff", "staff advance paisa", "tihar bonus staff",
        "daily wage helper",
    ],
    "Stock": [
        "china stock order", "iphone case stock", "maal kineko", "china bata maal aayo",
        "wholesale purchase cases", "airpods case stock", "stock refill", "new stock iphone 17 cases",
        "cargo charge china", "import duty on cases", "customs clearance charge", "maal ko paisa",
        "tempered glass stock", "purchase from wholesaler", "case haru kineko", "stok purchase",
        "aliexpress order", "1688 order payment", "supplier payment", "maal order advance",
        "covers kineko", "bulk order phone cases", "stock from kathmandu wholesaler",
        "shipping from guangzhou", "inventory purchase",
    ],
    "Utilities": [
        "electricity bill", "nea bill", "bijuli bill", "bijuli ko bill tireko", "internet bill",
        "worldlink bill", "vianet internet", "wifi bill", "ncell recharge", "ntc recharge",
        "phone bill shop", "khane pani bill", "water bill", "light bill", "data pack for shop phone",
        "bijli bill", "internet renew", "nea payment esewa", "mobile recharge", "electric bill",
        "net ko bill", "telephone bill", "wifi renew 3 months", "pani ko bill", "power bill",
    ],
    "Transport": [
        "pathao delivery", "delivery charge", "taxi fare", "bus bhada", "petrol", "bike petrol",
        "indrive parcel", "courier charge", "parcel pathayeko", "delivery to customer",
        "taxi to asan", "tempo bhada", "fuel for bike", "pathao lai diye", "upaya courier",
        "nepal can move", "delivry charge", "parcel send to pokhara", "bike servicing",
        "parking fee", "porter (bhariya) charge", "cargo to customer", "ride to wholesaler",
        "pathao parcel", "diesel",
    ],
    "Marketing": [
        "facebook ads", "facebook boost", "tiktok promotion", "instagram ads", "page boost",
        "banner printing", "flex print for offer", "dashain offer poster", "pamphlet printing",
        "influencer payment", "tiktok creator promotion", "ads for new arrivals", "boost post",
        "fb boost dashain", "google ads", "giveaway prize", "sticker printing for brand",
        "visiting card print", "promotion video edit", "insta sponsored post", "marketing expense",
        "sign board", "advertisement", "ad campaign", "promo offer flyer",
    ],
    "Supplies": [
        "packaging bags", "plastic bags", "bubble wrap", "tape", "carton box", "receipt book",
        "bill book print", "pen and register", "display stand", "price tag stickers",
        "zip lock bags", "packing material", "scissors and glue", "shopping bag print",
        "printer paper", "register khata", "hanger for display", "packing tape", "box for parcel",
        "label stickers", "cleaning supplies", "packet haru", "glass cleaner spray",
        "rubber band", "stapler pins",
    ],
    "Miscellaneous": [
        "chiya khaja", "tea and snacks", "lunch for staff", "chiya", "khaja",
        "bank charge", "esewa service charge", "donation", "puja samagri", "shop cleaning",
        "small repair", "lock repair", "shutter repair", "guest ko lagi chiya", "water jar",
        "misc expense", "tihar decoration", "dashain decoration", "fine paid", "tips",
        "photocopy", "nagar palika fee", "ward office tax", "first aid", "pooja for new shop",
    ],
}

texts = [text for category, items in EXAMPLES.items() for text in items]
labels = [category for category, items in EXAMPLES.items() for text in items]
print(f"Training examples: {len(texts)} across {len(EXAMPLES)} categories")

# ---------- 2. Split: 75% to learn from, 25% kept hidden for testing ----------
train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts, labels, test_size=0.25, random_state=42, stratify=labels
)

# ---------- 3. The model ----------
# TF-IDF turns text into numbers. Using character pieces (2-4 letters) instead of whole words
# helps with typos and Nepali spellings: "bijuli", "bijli" and "bijuli ko" share pieces.
# Logistic Regression then learns which pieces point to which category.
model = make_pipeline(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True),
    LogisticRegression(max_iter=2000, C=10),
)

# ---------- 4. Train ----------
model.fit(train_texts, train_labels)

# ---------- 5. Test on examples the model has NEVER seen ----------
predictions = model.predict(test_texts)
accuracy = accuracy_score(test_labels, predictions)
print(f"\nAccuracy on unseen examples: {accuracy:.0%}\n")
print(classification_report(test_labels, predictions, zero_division=0))

print("Mistakes on the test set:")
for text, true, predicted in zip(test_texts, test_labels, predictions):
    if true != predicted:
        print(f"  '{text}': should be {true}, model said {predicted}")

# ---------- 6. Train on ALL examples for the final model, and save it ----------
model.fit(texts, labels)
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/expense_categorizer.joblib")
print("\nSaved the final model to models/expense_categorizer.joblib")

# ---------- 7. Try it on brand-new descriptions ----------
print("\nTrying the model on new descriptions:")
for text in ["bijuli bill tireko", "pathao ma parcel pathayeko", "staff lai talab",
             "facebook page boost", "china bata airpods case aayo", "chiya pasal"]:
    category = model.predict([text])[0]
    confidence = model.predict_proba([text]).max()
    print(f"  '{text}' -> {category} ({confidence:.0%} sure)")

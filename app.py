"""Amazon Sales EDA dashboard. Run with:  streamlit run app.py"""
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from textblob import TextBlob

st.set_page_config(page_title="Amazon Sales Analysis", layout="wide")

STOPWORDS = {"with", "for", "and", "the", "of", "to", "in", "a", "on", "|", "-", "&", "(", ")", "+", ","}


# ---------- 1. Load and clean ----------
@st.cache_data  # runs once per file, not on every click
def load_data(file):
    df = pd.read_csv(file)

    # Remove ₹ , % and turn text into numbers
    for col in ["discounted_price", "actual_price", "discount_percentage", "rating_count"]:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(r"[₹,%]", "", regex=True), errors="coerce")

    # One row has "|" as its rating; the notebook replaced it with 3.9
    df["rating"] = pd.to_numeric(df["rating"].replace("|", "3.9"), errors="coerce")
    df["rating_count"] = df["rating_count"].fillna(df["rating_count"].median())

    # "Electronics|Cables|USB" -> main = Electronics, sub = USB
    df["main_category"] = df["category"].str.split("|").str[0]
    df["sub_category"] = df["category"].str.split("|").str[-1]
    return df


@st.cache_data  # sentiment is slow, so cache it
def add_sentiment(df):
    text = df["review_content"].fillna("").astype(str)
    return df.assign(sentiment=text.apply(lambda t: TextBlob(t).sentiment.polarity))


def bar_chart(series, xlabel, title):
    """Horizontal bars, so long names stay readable."""
    fig, ax = plt.subplots(figsize=(10, max(3, len(series) * 0.4)))
    sns.barplot(x=series.values, y=series.index.astype(str), ax=ax, color="steelblue")
    ax.set(xlabel=xlabel, ylabel="", title=title)
    st.pyplot(fig)
    plt.close(fig)


# ---------- 2. Sidebar: upload and filters ----------
st.title("📦 Amazon Sales Analysis")

file = st.sidebar.file_uploader("Upload amazon.csv", type="csv")
if file is None:
    st.info("Upload amazon.csv in the sidebar to start.")
    st.stop()  # nothing below runs until there is a file

data = load_data(file)

all_categories = sorted(data["main_category"].unique())
chosen = st.sidebar.multiselect("Main category", all_categories, default=all_categories)
top_n = st.sidebar.slider("Number of items in charts", 5, 30, 10)

df = data[data["main_category"].isin(chosen)]
if df.empty:
    st.warning("Select at least one category.")
    st.stop()

# ---------- 3. Headline numbers ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Average rating", f"{df['rating'].mean():.2f}")
c3.metric("Average discount", f"{df['discount_percentage'].mean():.1f}%")
c4.metric("Median selling price", f"₹{df['discounted_price'].median():,.0f}")

overview, categories, prices, products, reviews, stats_tab = st.tabs(
    ["Overview", "Categories", "Prices", "Products", "Reviews", "Correlation"]
)

# ---------- 4. Tabs ----------
with overview:
    st.subheader("Cleaned data")
    st.dataframe(df)
    st.subheader("Summary statistics")
    st.dataframe(df.describe())
    st.subheader("Missing values")
    st.dataframe(df.isna().sum().rename("missing"))
    st.write("Duplicate rows:", int(df.duplicated().sum()))

with categories:
    grouped = df.groupby("sub_category")
    st.subheader("Q1 & Q9: Highest rated categories")
    ratings = grouped["rating"].mean().sort_values(ascending=False)
    bar_chart(ratings.head(top_n), "Average rating", f"Top {top_n} categories by rating")

    st.subheader("Q4: Average discount by category")
    discounts = grouped["discount_percentage"].mean().sort_values(ascending=False)
    bar_chart(discounts.head(top_n), "Average discount (%)", f"Top {top_n} categories by discount")

    st.subheader("Q2: Most rated products in a category")
    sub = st.selectbox("Category", sorted(df["sub_category"].unique()))
    st.dataframe(
        df[df["sub_category"] == sub].nlargest(5, "rating_count")[["product_name", "rating", "rating_count"]],
        hide_index=True,
    )

with prices:
    st.subheader("Q3: Discounted vs actual price")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col in zip(axes, ["discounted_price", "actual_price"]):
        sns.histplot(df[col], bins=30, ax=ax)
        ax.set_title(col)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Actual price vs rating")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.scatterplot(data=df, x="actual_price", y="rating", alpha=0.5, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

with products:
    st.subheader("Q5: Most frequent product names")
    st.dataframe(df["product_name"].value_counts().head(top_n))

    st.subheader("Q6: Most common keywords")
    words = Counter(
        word
        for name in df["product_name"]
        for word in name.lower().split()
        if word not in STOPWORDS
    )
    keywords = pd.Series(dict(words.most_common(top_n)))
    bar_chart(keywords, "Count", "Top keywords")

with reviews:
    st.subheader("Q7: Most positive reviews")
    scored = add_sentiment(data)  # score the full data once, then filter
    scored = scored[scored["main_category"].isin(chosen)]
    st.dataframe(
        scored.nlargest(top_n, "sentiment")[["product_name", "review_title", "review_content", "sentiment"]],
        hide_index=True,
    )

with stats_tab:
    st.subheader("Q8: Price vs rating")
    r = df["discounted_price"].corr(df["rating"])
    st.metric("Correlation: discounted price vs rating", f"{r:.3f}")

    method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
    numeric = df[["discounted_price", "actual_price", "discount_percentage", "rating", "rating_count"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(numeric.corr(method=method), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

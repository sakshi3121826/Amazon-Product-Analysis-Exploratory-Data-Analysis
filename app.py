import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

st.set_page_config(
    page_title="Amazon Sales Analysis",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Amazon Sales Analysis Dashboard")
st.caption("Exploratory Data Analysis of Amazon products, prices, discounts and customer ratings")

# -----------------------------
# Load dataset
# -----------------------------
st.sidebar.header("Dataset")
uploaded_file = st.sidebar.file_uploader("Upload amazon.csv", type=["csv"])

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

if uploaded_file is not None:
    raw_df = load_data(uploaded_file)
else:
    try:
        raw_df = pd.read_csv("amazon.csv")
        st.sidebar.success("Loaded amazon.csv from the app folder")
    except FileNotFoundError:
        st.info("Please upload your **amazon.csv** file using the sidebar to view the dashboard.")
        st.stop()

df = raw_df.copy()

required_columns = [
    "product_id", "product_name", "category", "discounted_price",
    "actual_price", "discount_percentage", "rating", "rating_count"
]
missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    st.error(f"These required columns are missing from the dataset: {', '.join(missing_columns)}")
    st.stop()

# -----------------------------
# Data cleaning
# -----------------------------
def clean_price(series):
    return pd.to_numeric(
        series.astype(str)
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="coerce"
    )

df["discounted_price"] = clean_price(df["discounted_price"])
df["actual_price"] = clean_price(df["actual_price"])

df["discount_percentage"] = pd.to_numeric(
    df["discount_percentage"].astype(str)
    .str.replace("%", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip(),
    errors="coerce"
)

# The notebook converts this field to a fraction before later calculating
# discount percentage again. Here it is kept consistently as a percentage.
if df["discount_percentage"].dropna().max() is not None:
    if df["discount_percentage"].dropna().max() <= 1:
        df["discount_percentage"] = df["discount_percentage"] * 100

df["rating"] = pd.to_numeric(
    df["rating"].astype(str).str.replace("|", "3.9", regex=False).str.strip(),
    errors="coerce"
)
df["rating_count"] = pd.to_numeric(
    df["rating_count"].astype(str).str.replace(",", "", regex=False).str.strip(),
    errors="coerce"
)

# Recalculate discount percentage from prices where possible.
valid_prices = df["actual_price"].notna() & (df["actual_price"] != 0) & df["discounted_price"].notna()
df.loc[valid_prices, "discount_percentage"] = (
    (df.loc[valid_prices, "actual_price"] - df.loc[valid_prices, "discounted_price"])
    / df.loc[valid_prices, "actual_price"] * 100
)

df["category"] = df["category"].fillna("Unknown").astype(str)
df["product_name"] = df["product_name"].fillna("Unknown Product").astype(str)

# -----------------------------
# Sidebar filters
# -----------------------------
st.sidebar.header("Filters")
categories = sorted(df["category"].dropna().unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Select category",
    options=categories,
    default=categories
)

filtered_df = df[df["category"].isin(selected_categories)].copy()

if filtered_df.empty:
    st.warning("No data available for the selected category filters.")
    st.stop()

# -----------------------------
# Overview
# -----------------------------
st.subheader("📊 Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Products", f"{len(filtered_df):,}")
c2.metric("Average Rating", f"{filtered_df['rating'].mean():.2f}" if filtered_df["rating"].notna().any() else "N/A")
c3.metric("Average Discount", f"{filtered_df['discount_percentage'].mean():.1f}%" if filtered_df["discount_percentage"].notna().any() else "N/A")
c4.metric("Total Rating Count", f"{filtered_df['rating_count'].sum():,.0f}" if filtered_df["rating_count"].notna().any() else "N/A")

with st.expander("View dataset preview and data quality"):
    st.write("**Dataset preview**")
    st.dataframe(filtered_df.head(10), use_container_width=True)
    quality = pd.DataFrame({
        "Missing Values": filtered_df.isna().sum(),
        "Missing Percentage": (filtered_df.isna().mean() * 100).round(2)
    })
    st.write("**Missing values**")
    st.dataframe(quality, use_container_width=True)
    st.write(f"Duplicate rows: **{filtered_df.duplicated().sum():,}**")

st.divider()

# -----------------------------
# Rating analysis
# -----------------------------
st.subheader("⭐ Rating Analysis")
rating_by_category = (
    filtered_df.groupby("category", as_index=False)["rating"]
    .mean()
    .dropna()
    .sort_values("rating", ascending=False)
)

if not rating_by_category.empty:
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=rating_by_category, x="category", y="rating", ax=ax)
    ax.set_title("Average Rating by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Average Rating")
    ax.tick_params(axis="x", rotation=75)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(rating_by_category, use_container_width=True)

top5_categories = rating_by_category.head(5)
if not top5_categories.empty:
    st.markdown("**Top 5 categories with highest average ratings**")
    st.dataframe(top5_categories, use_container_width=True)

st.divider()

# -----------------------------
# Top reviewed products
# -----------------------------
st.subheader("🔥 Top Reviewed Products by Category")
if {"product_name", "rating_count"}.issubset(filtered_df.columns):
    top_reviewed = (
        filtered_df.sort_values("rating_count", ascending=False, na_position="last")
        .groupby("category", group_keys=False)
        .head(5)
        [["category", "product_name", "rating", "rating_count", "discounted_price"]]
    )
    st.dataframe(top_reviewed, use_container_width=True)

    chart_data = top_reviewed.dropna(subset=["rating_count"])
    if not chart_data.empty:
        fig, ax = plt.subplots(figsize=(11, 5))
        sns.scatterplot(data=chart_data, x="category", y="rating_count", size="rating_count",
                        sizes=(30, 220), alpha=0.65, legend=False, ax=ax)
        ax.set_yscale("log")
        ax.set_title("Top Reviewed Products by Category")
        ax.set_xlabel("Category")
        ax.set_ylabel("Rating Count (log scale)")
        ax.tick_params(axis="x", rotation=75)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

st.divider()

# -----------------------------
# Price and discount analysis
# -----------------------------
st.subheader("💰 Price and Discount Analysis")
p1, p2 = st.columns(2)

with p1:
    price_data = filtered_df[["actual_price", "discounted_price"]].melt(
        var_name="Price Type", value_name="Price"
    ).dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data=price_data, x="Price", hue="Price Type", bins=30, element="step",
                 stat="count", common_norm=False, ax=ax)
    ax.set_title("Actual Price vs Discounted Price")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with p2:
    discount_data = filtered_df["discount_percentage"].dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(discount_data, bins=25, kde=True, ax=ax)
    ax.set_title("Discount Percentage Distribution")
    ax.set_xlabel("Discount Percentage")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

discount_by_category = (
    filtered_df.groupby("category", as_index=False)["discount_percentage"]
    .mean()
    .dropna()
    .sort_values("discount_percentage", ascending=False)
)
if not discount_by_category.empty:
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=discount_by_category, x="category", y="discount_percentage", ax=ax)
    ax.set_title("Average Discount Percentage by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Average Discount (%)")
    ax.tick_params(axis="x", rotation=75)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(discount_by_category, use_container_width=True)

st.divider()

# -----------------------------
# Popular products and keywords
# -----------------------------
st.subheader("🏆 Popular Products")
popular_products = (
    filtered_df.groupby("product_name", as_index=False)
    .agg(
        Product_Count=("product_name", "size"),
        Total_Rating_Count=("rating_count", "sum"),
        Average_Rating=("rating", "mean")
    )
    .sort_values("Total_Rating_Count", ascending=False)
    .head(10)
)
st.dataframe(popular_products, use_container_width=True)

st.subheader("🔎 Most Popular Product Keywords")
def extract_keywords(name):
    words = re.findall(r"[a-zA-Z0-9]+", str(name).lower())
    return [word for word in words if len(word) > 2]

all_words = []
for product in filtered_df["product_name"].dropna():
    all_words.extend(extract_keywords(product))

if all_words:
    keyword_counts = pd.Series(all_words).value_counts().head(10).rename_axis("Keyword").reset_index(name="Count")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(data=keyword_counts, x="Count", y="Keyword", ax=ax)
    ax.set_title("Top 10 Product Keywords")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(keyword_counts, use_container_width=True)
else:
    st.write("No product keywords available.")

st.divider()

# -----------------------------
# Correlation
# -----------------------------
st.subheader("📈 Price and Rating Correlation")
corr_data = filtered_df[["discounted_price", "rating"]].dropna()
if len(corr_data) >= 2:
    correlation = corr_data["discounted_price"].corr(corr_data["rating"])
    st.metric("Correlation: Discounted Price vs Rating", f"{correlation:.3f}" if pd.notna(correlation) else "Not available")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=corr_data, x="discounted_price", y="rating", alpha=0.5, ax=ax)
    ax.set_title("Discounted Price vs Rating")
    ax.set_xlabel("Discounted Price")
    ax.set_ylabel("Rating")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
else:
    st.info("Not enough valid price and rating values to calculate correlation.")

st.caption("Note: This dashboard is based on the uploaded Amazon dataset. Ratings and discounts are cleaned for analysis; correlation does not imply causation.")

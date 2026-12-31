pip install -r requirements.txt
streamlit run app.py
import pandas as pd
import plotly.express as px
import streamlit as st
from textblob import TextBlob

st.set_page_config(page_title="Amazon Sales Dashboard", layout="wide")
st.title("Amazon Sales Dashboard")


@st.cache_data
def load_data(source):
    df = pd.read_csv(source)
    for col in ["discounted_price", "actual_price", "discount_percentage", "rating", "rating_count"]:
        cleaned = df[col].astype(str).str.replace(r"[₹,%]", "", regex=True)
        df[col] = pd.to_numeric(cleaned, errors="coerce")
    df = df.dropna(subset=["discounted_price", "actual_price", "rating"]).copy()
    df["rating_count"] = df["rating_count"].fillna(df["rating_count"].median())
    df["main_category"] = df["category"].str.split("|").str[0]
    text = df["review_content"].fillna("").astype(str)
    df["sentiment"] = text.apply(lambda t: TextBlob(t).sentiment.polarity)
    return df


uploaded = st.sidebar.file_uploader("Upload amazon.csv", type="csv")
try:
    df = load_data(uploaded if uploaded else "amazon.csv")
except FileNotFoundError:
    st.info("Please upload amazon.csv from the sidebar.")
    st.stop()

categories = sorted(df["main_category"].dropna().unique())
selected = st.sidebar.multiselect("Category", categories, default=categories)
df = df[df["main_category"].isin(selected)]
if df.empty:
    st.warning("Select at least one category.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Products", f"{df['product_id'].nunique():,}")
c2.metric("Average rating", f"{df['rating'].mean():.2f}")
c3.metric("Average discount", f"{df['discount_percentage'].mean():.1f}%")
c4.metric("Median price", f"₹{df['discounted_price'].median():,.0f}")

tab1, tab2, tab3, tab4 = st.tabs(["Categories", "Pricing", "Products", "Reviews"])

with tab1:
    summary = df.groupby("main_category", as_index=False)[["rating", "discount_percentage"]].mean()
    st.plotly_chart(px.bar(summary.sort_values("rating", ascending=False),
                           x="main_category", y="rating", title="Average rating by category"))
    st.plotly_chart(px.bar(summary.sort_values("discount_percentage", ascending=False),
                           x="main_category", y="discount_percentage", title="Average discount (%) by category"))

with tab2:
    prices = df[["actual_price", "discounted_price"]].melt(var_name="type", value_name="price")
    st.plotly_chart(px.histogram(prices, x="price", color="type", barmode="overlay",
                                 nbins=60, title="Actual vs discounted price"))
    st.plotly_chart(px.scatter(df, x="discounted_price", y="rating", title="Price vs rating"))
    st.write(f"Correlation between price and rating: **{df['discounted_price'].corr(df['rating']):.2f}**")

with tab3:
    st.subheader("Top 10 products by rating count")
    top = df.drop_duplicates("product_id").nlargest(10, "rating_count")
    st.dataframe(top[["product_name", "main_category", "rating", "rating_count"]], hide_index=True)
    st.subheader("Popular keywords")
    words = df["product_name"].str.lower().str.findall(r"[a-z]{3,}").explode()
    words = words[~words.isin(["for", "with", "and", "the"])].value_counts().head(15)
    st.bar_chart(words)

with tab4:
    st.subheader("Most positive reviews")
    best = df.nlargest(10, "sentiment")
    st.dataframe(best[["product_name", "review_content", "sentiment"]], hide_index=True)

 ## Amazon Product Analysis & Exploratory Data Analysis (EDA)

## Project Overview

This project explores an Amazon product dataset using Python. The analysis focuses on product categories, listed prices, discounts, customer ratings, review counts, and customer review text.

The goal is to clean and understand the data, identify product-level patterns, and communicate useful observations through exploratory data analysis and visualizations.

> **Dataset note:** The available data contains product listings, prices, ratings, and review information. It does not provide confirmed units sold or transaction-level revenue, so this project should not be interpreted as a complete sales-performance analysis.

## Dataset

- **Rows:** 1,465
- **Columns:** 16
- **Source file used in the notebook:** `amazon.csv`

### Main columns

| Column | Description |
|---|---|
| `product_id` | Unique product identifier |
| `product_name` | Product name |
| `category` | Product category hierarchy |
| `discounted_price` | Listed discounted price |
| `actual_price` | Listed original price |
| `discount_percentage` | Advertised discount percentage |
| `rating` | Product rating |
| `rating_count` | Number of ratings |
| `about_product` | Product description |
| `user_id`, `user_name` | Reviewer identifiers and names |
| `review_id` | Review identifier(s) |
| `review_title` | Review title(s) |
| `review_content` | Review text |
| `img_link` | Product image URL |
| `product_link` | Product page URL |

## Tools & Technologies

- Python
- Google Colab / Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy (statistical testing, where used in the notebook)

## Project Workflow

1. **Data loading** – Load the CSV file into a Pandas DataFrame.
2. **Data inspection** – Review the dataset dimensions, columns, data types, and sample records.
3. **Data cleaning** – Prepare price, discount, rating, and rating-count fields for analysis; inspect missing values and duplicates.
4. **Exploratory data analysis** – Use descriptive statistics, grouping, and aggregation to examine product and category patterns.
5. **Data visualization** – Create charts to communicate comparisons and distributions.
6. **Statistical analysis** – Apply statistical tests included in the notebook to investigate selected relationships.
7. **Business interpretation** – Summarize observations that may help understand product ratings, discounts, and review engagement.

## Analysis Areas

The notebook explores questions and themes such as:

- Which product categories have the highest average ratings?
- Which products have the highest rating counts within each category?
- How do discounted prices compare with actual prices?
- How do discount levels vary across categories?
- Which products receive comparatively high customer engagement, based on rating counts?
- Is there an observable relationship between product price and rating?
- What patterns can be explored in customer review text?

Visualizations include category comparisons and product-level charts. The notebook also includes grouping, aggregation, pivot-table work, correlation analysis, and statistical testing.

## How to Run

1. Download or clone this project repository.
2. Place `amazon.csv` in the notebook's working directory (or update the file path).
3. Open the notebook in Google Colab or Jupyter Notebook.
4. Install the required libraries if they are not already available:

   ```bash
   pip install pandas numpy matplotlib seaborn scipy
   ```

5. Run the notebook cells in order.

The notebook currently loads the dataset from `/content/amazon.csv`, which is a Google Colab path. Change this path if you run the notebook locally.

## Key Limitations

- The dataset contains 1,465 product records; findings describe this dataset and may not represent all Amazon products.
- `rating_count` measures the number of ratings, not the number of purchases or units sold.
- Product prices and discounts are listed values in the dataset and may change over time.
- Review-related fields may contain multiple entries combined in a single product row. Interpret review-level conclusions carefully unless those fields are first split into individual reviews.
- Correlation does not establish causation.

## Project Outcome

This project demonstrates a practical Python EDA workflow, including data inspection, cleaning, aggregation, visualization, and statistical exploration. It is intended as a learning and portfolio project for developing Data Analyst skills.

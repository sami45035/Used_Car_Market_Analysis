# 🚗 CarScope: finding genuinely good used-car deals

[![tests](https://github.com/sami45035/Used_Car_Market_Analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/sami45035/Used_Car_Market_Analysis/actions/workflows/tests.yml)

CarScope scrapes used-car listings in Hyderabad, estimates a **fair-price range** for every car,
ranks listings by value for money and explains each recommendation. It started as an EDA
project (Phase 1, below) and grew into a validated pricing model and recommender app.

## Results (Hyderabad, 2,237 listings, 2026-12-10)

| | Original baseline | CarScope |
|---|---|---|
| Fair-price error, random 5-fold CV | 12.2% | **9.5%** |
| Fair-price error, car models not seen in training | 22.8% | **18.3%** |
| Asking prices inside the P10–P90 range (target 80%) | 65% | **81%** |
| Cars below P10 ("Great deal"), budget vs luxury tier (target 10% each) | 18% vs 0% | **9% vs 4%** |

Every comparison is reproducible on identical folds: `python -m carscope.ablation` →
[reports/ablation.md](reports/ablation.md).

## How it works

1. **Daily scrape.** The Cars24 listing API, polite (1 request/s). Each snapshot has a manifest of which brands were scraped completely.
2. **Fair price (P50).** A 50/50 blend of two models on log price:
   - Ridge regression, using the words in the variant name ("VXI PLUS 1.2 AMT" → VXI, PLUS, 1.2, AMT) so rare trims learn from common ones.
   - LightGBM, which captures non-linear depreciation.
3. **Fair-price range (P10–P90).**
   - LightGBM quantile models set how wide each car's range is.
   - The range is then calibrated with Mondrian conformal prediction, separately per price tier and for rare car models, and separately for the low and high ends.
   - This removed a bias that labelled cheap cars "Great deal" and expensive cars "Overpriced" far too often.
4. **No car prices itself.** The fair prices shown in the app are out-of-fold predictions.
5. **Value score.** How far below its fair price a car is listed, plus how its mileage, age and owner count compare with the other cars matching the buyer's filters. The weights can be changed in the app.
6. **Explanations.** Ridge contributions plus LightGBM TreeSHAP, blended with the same weights, so the per-feature effects add up exactly to the fair price.

Hard questions and honest answers (asking vs sale price, leakage, conformal guarantees,
what failed): [docs/INTERVIEW_PREP.md](docs/INTERVIEW_PREP.md).

## In progress: are the "deals" real?

The model is trained on *asking* prices. To test whether its "Great deal" labels mean
anything, the daily snapshots track when each listing disappears (probably sold). The
next step is a survival analysis (Kaplan–Meier, Cox) of whether flagged deals sell faster
than fairly priced cars in the same segment. Snapshots began on 2026-12-10.

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                           # 20 tests
python -m carscope.scrape --cities hyderabad        # optional: fresh snapshot (~2 min)
python -m carscope.pipeline                         # clean, validate, calibrate, train
streamlit run app/streamlit_app.py
```

On Windows, `scripts/daily_scrape.cmd` is the daily scrape job for Task Scheduler. It
appends to `logs/scrape.log`.

## Project structure

```
app/streamlit_app.py        recommender app (top picks, "why this car", market, method)
src/carscope/
  scrape.py                 Cars24 API client, snapshots + completeness manifest
  clean.py                  cleaning rules, relisted-car detection
  features.py               derived features
  model.py                  ridge + LightGBM blend, quantile ranges, Mondrian conformal
  ablation.py               reproducible model comparison (reports/ablation.md)
  recommend.py              filters, value score, ranking
  explain.py                exact per-feature explanations, peer comparison
  pipeline.py               raw snapshots -> model, scored listings, metrics
data/raw/                   daily snapshots (parquet + manifest; raw JSON kept local)
data/processed/             cleaned and scored listings
models/                     trained model and metrics.json
tests/                      unit tests (run by GitHub Actions on every push)
Used_Car_Market_Analysis_Finale.ipynb   Phase 1 EDA notebook
```

---
## Phase 1: Exploratory analysis (📊 Used Car Market Analysis using Web Scraping & EDA)

A data analysis project that collects real-world used car listing data through **API-based web scraping** and performs **Exploratory Data Analysis (EDA)** to understand the factors influencing resale prices in the used car market.

This project focuses on analyzing the **Hyderabad used car market** using data scraped from an online automobile marketplace.

---

### 🚀 Project Overview

The used car market is rapidly growing, making it difficult for buyers and sellers to determine the correct resale value of vehicles.

This project aims to:

* Collect real-world used car data using **web scraping**
* Clean and structure the collected dataset
* Perform **feature engineering**
* Conduct **Exploratory Data Analysis (EDA)**
* Identify **key factors influencing resale prices**

---

### 🎯 Problem Statement

The used car market is growing rapidly, making it difficult for buyers and sellers to determine the correct resale value of vehicles. This project analyzes a used car dataset using Exploratory Data Analysis (EDA) to understand how factors influencing used car prices in Hyderabad.

* Vehicle age
* Kilometers driven
* Brand reputation
* Fuel type
* Transmission type
* Ownership history

Understanding how these factors influence resale value can help **buyers, sellers, and marketplaces make better pricing decisions**.

---

### 🌐 Data Source

Dataset was collected through **API-based web scraping** from:

**Source:** [https://www.cars24.com](https://www.cars24.com)

Instead of using a pre-existing dataset, the project simulates a **real-world data collection pipeline** where data is extracted directly from a live website.

---

### ⚙️ Tech Stack

#### Programming Language

* Python

#### Libraries Used

* **Requests** – API based web scraping
* **Pandas** – Data processing
* **Matplotlib** – Data visualization
* **Seaborn** – Statistical visualization
* **Plotly** – Interactive visualizations

---

### 📦 Dataset Information

The dataset contains information about **used car listings in Hyderabad**.

#### Dataset Size

* **Total Records:** ~1500 listings
* **Total Features:** 13+ columns

#### Key Features

| Column             | Description                      |
| ------------------ | -------------------------------- |
| brand              | Car manufacturer                 |
| model              | Vehicle model                    |
| variant            | Model variant                    |
| year               | Manufacturing year               |
| price              | Resale price                     |
| fuel_type          | Petrol / Diesel / CNG / Electric |
| transmission       | Manual / Automatic               |
| km_driven          | Distance traveled                |
| ownership          | Number of previous owners        |
| body_type          | Hatchback / Sedan / SUV          |
| registration_state | Registration location            |

---

### 🧹 Data Cleaning

Before analysis, the dataset was checked for:

* Missing values
* Duplicate rows
* Data consistency

#### Observations

* No missing values were found
* No duplicate records were detected
* Data was clean and well structured

---

### 🛠 Feature Engineering

Additional features were created to extract deeper insights from the dataset.

#### Derived Features

* **car_age** → Current year − manufacturing year
* **price_segment** → Budget / Mid-range / Premium
* **km_per_year** → Vehicle usage intensity
* **price_per_year** → Depreciation indicator
* **is_first_owner** → Ownership classification

These features help analyze **vehicle depreciation, usage patterns, and market segmentation**.

---

### 📊 Exploratory Data Analysis (EDA)

EDA was performed in three stages:

#### 1️⃣ Univariate Analysis

Understanding the distribution of individual variables.

Examples:

* Price distribution
* Brand distribution
* Fuel type distribution
* Transmission type distribution
* Vehicle age distribution
* Kilometers driven distribution

---

#### 2️⃣ Bivariate Analysis

Understanding relationships between two variables.

Examples:

* Car Age vs Price
* Kilometers Driven vs Price
* Fuel Type vs Price
* Transmission Type vs Price
* Ownership vs Price
* Most listed car models by brand
* Price segment distribution

---

#### 3️⃣ Multivariate Analysis

Understanding relationships between multiple variables simultaneously.

Examples:

* Correlation heatmap
* Brand vs Body Type vs Price analysis

---

### 🔍 Key Insights

#### 🚗 Vehicle Age is the Strongest Price Driver

Older cars experience significant depreciation compared to newer vehicles.

#### 🛣 Usage Impacts Resale Value

Cars with higher mileage generally have lower resale prices.

#### 🏆 Market is Dominated by Few Brands

Brands like **Maruti and Hyundai dominate the resale listings**.

#### 🚙 SUVs Command Premium Prices

SUVs often maintain higher resale value compared to hatchbacks and sedans.

#### ⛽ Petrol and Diesel Dominate the Market

Electric and hybrid vehicles are still rare in the used car ecosystem.

#### 👤 Ownership History Matters

Single-owner vehicles generally maintain higher resale value.

---

### 📈 Business Insights

This analysis provides valuable insights for different stakeholders.

#### Buyers

Identify vehicles that provide **better value based on mileage, age, and brand reliability**.

#### Sellers

Understand **factors affecting resale pricing**.

#### Marketplaces

Improve **price recommendation systems and listing optimization**.

#### Data Science Applications

Provides a strong foundation for building **machine learning models for used car price prediction**.

---


---

## 📌 Future Work

* Time-on-market survival analysis of the deal labels (data collection running)
* Validate on time (train on earlier weeks, test on later ones) once enough snapshots exist
* More cities, with per-city calibration
* Recommend on expected time to sell, not just the discount

---

## 👨‍💻 Authors

* **MD. Sami Ur Rahaman **
* **Shaik Rizwan**
* **Saran Sri Bharagava posika**

Batch No: 474
Innomatics Research Labs

---

## ⭐ If you like this project

Give the repository a ⭐ on GitHub!

---

## 📜 License

This project is for **Educational and Research purposes**.

---



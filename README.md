# NASDAQ-Listed Securities — Exploratory Data Analysis & Interactive Dashboard

An interactive Exploratory Data Analysis (EDA) dashboard built with **Python**, **Pandas**, **NumPy**, **Matplotlib**, **Seaborn**, and **Streamlit** to analyze the universe of NASDAQ-listed securities.

---

## Project Objectives

In alignment with the **Data Visualization Dashboard Project Description**, this project fulfills all five core objectives:

1. **Load, clean, and analyze data using Pandas** — Implemented in `filters.py` and `notebooks/analysis.ipynb`, cleaning `data/nasdaq-listed (1).csv` (removing blank/footer rows, trimming whitespace, standardizing tickers) and engineering 16 analytical features from the raw dataset.
2. **Build a range of charts with Matplotlib and Seaborn** — Implemented in `charts.py`, providing all 10 required chart types (Pie Chart, Histogram, Line Chart, Bar Chart, Scatter Plot, Box Plot, Heatmap, Area Chart, Count Plot, and Violin Plot) with a unified theme, clear titles, labeled axes, and legends.
3. **Add an interactive frontend with filters and controls** — Implemented in `app.py` with linked sidebar filters (Category dropdown, Multi-Select, Numerical Range Slider, Alphabetical Sequence/Date Range filter, Keyword Search, and a one-click Reset/Clear Filters button) that update all 10 charts and KPI cards simultaneously.
4. **Present findings so that someone else can follow them without help** — Documented through KPI summary cards, grouped dashboard sections, an expandable data cleaning report, `notebooks/analysis.ipynb`, and the key insights in this `README.md`.
5. **Deploy or run the dashboard using Streamlit** — Built as a ready-to-run Streamlit web application (`streamlit run app.py`) with `requirements.txt` for reproducible setup.

---

## 1. Dataset Source & License

- **File:** `data/nasdaq-listed (1).csv`
- **Origin:** NASDAQ Trader Symbol Directory (`nasdaqlisted.txt` / DataHub `nasdaq-listings` open dataset mirror)
- **Source Link:** https://www.nasdaqtrader.com/trader.aspx?id=symboldirdefs (mirror: https://datahub.io/core/nasdaq-listings)
- **License:** Public Domain / Open Data (PDDL — Public Domain Dedication and License)
- **Snapshot Timestamp:** `05/29/2026 21:31` (extracted from the raw file footer)

---

## 2. Project Structure

```text
├── data/
│   └── nasdaq-listed (1).csv    # Original raw dataset
├── notebooks/
│   └── analysis.ipynb           # Step-by-step Exploratory Data Analysis (EDA)
├── app.py                       # Main Streamlit dashboard application
├── charts.py                    # 10 Matplotlib & Seaborn chart functions
├── filters.py                   # Data loading, cleaning, feature engineering, and filtering
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## 3. Installation & Setup

1. **Create and activate a virtual environment** (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Run the interactive dashboard:**
   ```powershell
   streamlit run app.py
   ```
   Then open the local URL shown in your terminal (typically `http://localhost:8501`).

---

## 4. Data Cleaning & Feature Engineering

The raw CSV contains **5,482 rows** and **2 columns** (`Symbol`, `Security Name`). `filters.py` performs automated cleaning and deterministic feature engineering:

- **Cleaning:**
  - Removed **1** completely blank row.
  - Removed **1** NASDAQ metadata footer row (`File Creation Time: 0529202621:31`).
  - Trimmed **5** leading/trailing whitespace inconsistencies and standardized ticker casing.
  - Verified **0** duplicate ticker symbols and **0** missing values after cleaning (**5,480** clean records).
- **Feature Engineering (expanding 2 raw columns to 16 analytical columns):**
  - **Categorical:** `Company_Name`, `Security_Descriptor`, `Security_Type`, `Asset_Class`, `Is_ETF`, `Is_SPAC_Related`, `Leverage_Strategy`, `Share_Class_Suffix`, `Initial_Letter`.
  - **Numerical:** `Ticker_Length`, `Name_Length`, `Company_Name_Length`, `Word_Count`, `Listing_Sequence`.

---

## 5. Key Insights

1. **Market Composition:** Across **5,480** clean NASDAQ listings, **Equities** account for **3,145** securities (**57.4%**), led by **Common Stock** (**2,462**) and **Ordinary Shares** (**683**).
2. **Strong ETF Presence:** **1,136** listings (**20.7%**) are **ETFs** (and **1,299** total in `ETF & Funds`), reflecting the rapid growth of single-stock, leveraged, and thematic funds on NASDAQ.
3. **SPAC & Derivative Instruments:** **701** listings (**12.8%**) belong to `SPAC & Derivatives` (**370** Warrants, **239** Units, **92** Rights), identifiable both from security descriptors and NASDAQ's 5th-letter ticker symbology (`W`, `U`, `R`).
4. **Naming & Ticker Conventions:** Ticker lengths average **4.03 characters** (ranging from **1 to 6**), while full security names average **41.06 characters** (median **39**, min **8**, max **245**) and **6.55 words** on average.
5. **Extensible Design:** Dropping another CSV with additional numeric, categorical, or datetime columns into `data/` automatically enables dataset switching and dynamic filter/chart adaptation.

---

## 6. Dashboard Features (All 10 Required Charts & Linked Filters)

- **10 Charts (Matplotlib & Seaborn):** Pie Chart, Count Plot, Histogram (with KDE), Bar Chart, Box Plot, Violin Plot, Line Chart, Area Chart, Scatter Plot, and Correlation Heatmap.
- **Linked Sidebar Filters:** Category dropdown, Multi-Select filter, Numerical Metric & Range Slider, Alphabetical Sequence (or Date) Range Filter, Keyword Search, and a one-click **Reset / Clear Filters** button.

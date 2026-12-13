# Walmart M5 Retail Demand & Promotional Uplift Analytics

An end-to-end retail data analytics project examining **46.88M+ active store-SKU records** across **30,490 products** and **10 Walmart stores** in California (`CA`), Texas (`TX`), and Wisconsin (`WI`) from January 2011 to June 2016.

![Walmart M5 Executive Dashboard](images/Walmart_M5_Executive_Dashboard.png)

🔗 **[View Interactive Tableau Dashboard on Tableau Public](PASTE_YOUR_TABLEAU_PUBLIC_LINK_HERE)**

---

## Business Problem & Objectives
Retail operations teams need to allocate inventory and store labor effectively across shifting weekly traffic, state-specific promotional calendars, and diverse product categories (`FOODS`, `HOUSEHOLD`, `HOBBIES`). This project diagnoses key revenue drivers, quantifies promotional lift, and flags high-sparsity departments at risk of shelf stockouts.

## Project Architecture & Repository Structure
```text
├── data/
│   ├── cleaned/                         # Aggregated fact & dimension tables + audit report
│   └── raw/                             # Excluded via .gitignore (Kaggle M5 source CSVs)
├── images/                              # 300 DPI Tableau dashboard & Python EDA visuals
├── sql/                                 # 20-query SQL diagnostic suite (CTEs, window functions)
├── cleaned_walmart_m5.py                # Memory-optimized Python ETL & cleaning pipeline
├── walmart_m5_eda.py                    # Statistical EDA & Welch's t-test validation script
└── Walmart_M5_Executive_Dashboard.twbx  # Packaged Tableau workbook
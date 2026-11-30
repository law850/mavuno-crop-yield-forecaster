# 🌱 Crop Yield Forecaster & Classifier (CSC 4110)

## 📖 Project Overview
This repository contains the full end-to-end machine learning pipeline built for the **CSC 4110 Practical Assessment (Group G3)**. 

The project addresses two main questions using the FAO-based Crop Yield Prediction Dataset (covering 101 countries, 10 crops, and the years 1990–2013):
1. **Regression:** What yield (hg/ha) can a crop be expected to give for a given country, year, rainfall, temperature, and pesticide use?
2. **Classification:** Do weather and inputs alone reveal which crop a record belongs to?

The final solution includes data cleaning, exploratory data analysis, regression modelling, classification, unsupervised learning, neural networks, and a deployed Streamlit web application.

## 🚀 Live Application
You can interact with the deployed Streamlit app here:
👉 **[https://mavuno-crop-yield-forecaster-m5syzvtchstemzv6vj4the.streamlit.app/](https://mavuno-crop-yield-forecaster-m5syzvtchstemzv6vj4the.streamlit.app/)**

## 🛠️ Technologies Used
* **Environment:** Google Colab, Python 3
* **Data Manipulation:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn` (Linear Regression, Ridge, Lasso, Logistic Regression, SVM, Random Forest, Gradient Boosting, K-Means, DBSCAN, PCA, MLP)
* **Reinforcement Learning:** `gymnasium` (FrozenLake Q-Learning)
* **Model Serialization:** `joblib`
* **Deployment:** Streamlit Community Cloud, GitHub

## 📁 Folder Structure
Here is an explanation of how the repository is organized:

* **`/app`**: Contains the Streamlit web application code (`app.py`) and the requirements file (`requirements.txt`) for deployment.
* **`/data`**: Contains the datasets used in the project.
    * `yield_df.csv` (Original raw data)
    * `stage1_crops.csv` (Cleaned data before transformation)
    * `clean_crops.csv` (Fully transformed data ready for modelling)
* **`/models`**: Contains the final trained machine learning model (`G03_model.joblib`) bundled with its scaler.
* **`/notebooks`**: Contains all the Jupyter/Colab notebooks for every module (Tasks 1 through 9). Each notebook corresponds to a specific phase of the machine learning lifecycle.
* **`/outputs`**: Contains all generated plots, charts, and evaluation metrics (e.g., confusion matrices, correlation heatmaps, fairness.csv, and the app screenshot).
* **`/report`**: Contains the Responsible AI Model Card (`model_card.md`).
* **`/tests`**: Contains the `smoke_test.py` script to ensure the model loads and predicts correctly.

## 🧠 The Machine Learning Journey (What Happened)

Building this model was a journey involving several critical stages:
1. **Data Cleaning & Leakage Prevention:** We removed duplicates, fixed data types, and capped extreme outliers in pesticide usage using the IQR rule. Crucially, we performed a **time-based split** (training on years 1990–2009 and testing on 2010–2013) rather than a random split, preventing the model from "seeing the future."
2. **Feature Engineering:** The target variable (yield) was highly skewed, so we applied a logarithmic transformation (`log_yield`). We frequency-encoded the 101 countries and one-hot encoded the 10 crop types.
3. **Modelling:**
   * We built custom Gradient Descent from scratch and compared it to `scikit-learn`.
   * We evaluated Polynomial, Ridge, and Lasso regression models.
   * For classification, we tested Logistic Regression, KNN, Naive Bayes, SVMs, Decision Trees, and Random Forests.
   * We used K-Means and PCA to cluster countries by climate, and DBSCAN to find outlier countries.
   * We trained a Reinforcement Learning agent (Q-Learning) to navigate the FrozenLake environment.
4. **Deployment Challenges:** 
   * The original Random Forest model was 30MB, which exceeded GitHub's 25MB limit. We switched to a heavily regularized **Ridge Regression** model (3KB), which provided similar accuracy but allowed for seamless cloud deployment.
   * We encountered multiple `scikit-learn` version clashes between Colab and the Streamlit Cloud environment. We solved this by decoupling the `StandardScaler` and the `Ridge` model, saving them as a dictionary bundle, and scaling user inputs manually inside the app.
   * We had to ensure file paths (`../models/` vs `models/`) were perfectly aligned with Streamlit's root execution environment.



## 🌾 App Description for Agricultural Extension Officers
The web app allows an agricultural extension officer to enter the expected rainfall, average temperature, and pesticide use for a specific country and year. By clicking "Predict Yield," the app uses a trained machine learning model to forecast the expected crop yield. The results are displayed in both scientific units (hg/ha) and practical units (tonnes per hectare). This helps extension officers advise farmers on what crop yields to expect based on weather and input conditions.

## 🏃‍♂️ How to Run Locally
1. Clone this repository: `git clone https://github.com/law850/mavuno-crop-yield-forecaster.git`
2. Install the required packages: `pip install -r app/requirements.txt`
3. Run the Streamlit app: `streamlit run app/app.py`

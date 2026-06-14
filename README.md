# California Housing Price Prediction

An end-to-end Machine Learning project that predicts median house values in California based on the classic California Housing dataset (derived from the 1990 U.S. Census). 

This project demonstrates a structured ML workflow, including stratified data splitting, robust preprocessing pipelines with data imputation and feature scaling, model exploration, cross-validation evaluation, and an automated production-ready training/inference script.

---

## 📌 Project Aim & Objectives
The goal of this project is to build a regression model that accurately predicts the `median_house_value` of a district given geographic, demographic, and economic features. 

### Key Highlights:
* **Data Exploration & Splitting:** Implements `StratifiedShuffleSplit` based on income categories to prevent sampling bias, ensuring the training and test sets accurately reflect the overall population.
* **Production Architecture:** Features a unified, reusable `ColumnTransformer` preprocessing pipeline to eliminate data leakage during training and inference.
* **Dual Mode Execution:** `main.py` dynamically handles both the **Training Phase** (saving the serialized pipeline and model) and the **Inference Phase** (loading saved artifacts to generate predictions on new data).

---

## 🛠️ Tech Stack & Libraries
This project is built using Python and leverages the standard data science ecosystem:

* **Language:** Python 3.x
* **Data Manipulation:** `pandas`, `numpy`
* **Machine Learning framework:** `scikit-learn`
* **Model Serialization:** `joblib`

---

## 📊 Feature Preprocessing & Engineering
To prepare the raw housing data for machine learning algorithms, the data passes through a structured preprocessing pipeline:

1.  **Stratified Binning:** Creates a temporary `income_cat` feature to perform stratified sampling based on `median_income`.
2.  **Numerical Pipeline:**
    * **Imputation:** Handles missing values by replacing them with the **median** value of that column (`SimpleImputer`).
    * **Scaling:** Minimizes feature scale disparities using **Standardization** (`StandardScaler`).
3.  **Categorical Pipeline:**
    * **Encoding:** Converts the textual geographic feature (`ocean_proximity`) into numeric binary vectors via **One-Hot Encoding** (`OneHotEncoder`), gracefully ignoring unknown categories during inference.

---

## 🤖 Model Evaluation & Selection
The script `Find_The_Best_Model.py` explores three different regression algorithms, evaluating them using Root Mean Squared Error (RMSE) on the training set and evaluating generalization performance using **10-Fold Cross-Validation**:

| Model | Evaluation Method | Performance Highlight |
| :--- | :--- | :--- |
| **Linear Regression** | Training RMSE & 10-Fold CV | Baseline regression performance. |
| **Decision Tree Regressor** | Training RMSE & 10-Fold CV | High risk of overfitting on training data; validated via CV variance. |
| **Random Forest Regressor** | Training RMSE & 10-Fold CV | **Selected Model.** Ensemble method yielding superior generalization. |

---

## 📂 Project Structure
```text
├── Find_The_Best_Model.py   # Model exploration, training, and 10-fold Cross-Validation
├── main.py                  # Production script (Dynamic Training / Inference runner)
├── housing.csv              # Source California housing dataset (Required for training)
├── input.csv                # Sample incoming data for inference
├── output.csv               # Generated predictions file containing "median_house_value"
├── model.pkl                # Serialized trained Random Forest model (Generated after training)
└── pipeline.pkl             # Serialized data preprocessing pipeline (Generated after training)

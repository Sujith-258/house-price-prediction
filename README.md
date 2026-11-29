# 🏠 House Price Prediction

A Machine Learning project that predicts California district-level median house values using **Random Forest Regression** and provides an interactive interface built with **Streamlit**.

## 🚀 Project Overview

This project uses the California Housing dataset from Scikit-learn to train and evaluate regression models.

Two algorithms were compared:
- Linear Regression
- Random Forest Regression

Random Forest achieved the better performance on the test dataset.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## 📊 Model Performance

| Metric | Random Forest |
|---|---:|
| MAE | 0.328 |
| RMSE | 0.506 |
| R² Score | 0.805 |

## 📁 Project Structure

```text
house-price-prediction/
├── models/
├── app.py
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

The trained model and test-data files are generated locally by `train.py` and are not included in GitHub.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Sujith-258/house-price-prediction.git
cd house-price-prediction
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Train the model

```bash
python train.py
```

This generates the trained model and test-data files inside the `models/` folder.

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

## 📈 Features

- Predict estimated California district-level house values.
- Compare USD and INR estimates.
- Visualize Random Forest feature importance.
- View model evaluation metrics.
- Interactive Streamlit interface.

## ⚠️ Disclaimer

This project uses historical California Housing data based on 1990 census information. Predictions are educational estimates and should not be treated as current property market valuations.

## 👨‍💻 Author

**Sujith D**

GitHub: [Sujith-258](https://github.com/Sujith-258)

---

⭐ If you find this project useful, consider giving it a star!
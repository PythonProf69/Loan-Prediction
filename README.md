# Loan Status Prediction Model

This project contains a Python script that trains a **Support Vector Machine (SVM)** model to predict whether a loan application will be approved based on a set of applicant details. The script handles data cleaning, preprocessing, model training, evaluation, and saves the final trained model for future use.

-----

## 📋 Features

  * **Data Cleaning:** Handles missing values by dropping rows with incomplete data.
  * **Data Preprocessing:** Encodes categorical features (like Gender, Marital Status, Education, etc.) into a numerical format suitable for machine learning.
  * **Model Training:** Utilizes a Support Vector Machine (SVM) with a linear kernel to build the classifier.
  * **Model Evaluation:** Calculates and displays the accuracy of the model on a held-out test set.
  * **Model Persistence:** Saves the trained model to a file (`loan_status_model.pkl`) using `joblib`.

-----

## 📂 Project Structure

```
.
├── train.csv
├── train_model.py
└── loan_status_model.pkl
```

-----

## ⚙️ Setup and Installation

### **Prerequisites**

  * Python 3.7+
  * pip package manager

### **Installation**

1.  **Clone the Repository (Optional)**: If your project is on Git, clone it. Otherwise, ensure your files are in the same directory.

2.  **Install Dependencies**: It's recommended to work within a virtual environment. Install all the required Python libraries with the following command:

    ```bash
    pip install pandas numpy scikit-learn seaborn matplotlib joblib
    ```

-----

## 🚀 Usage

To train the model, simply run the main script from your terminal. Make sure the `train.csv` dataset is present in the same directory.

```bash
python train_model.py
```

Upon execution, the script will:

1.  Load and preprocess the `train.csv` data.
2.  Split the data, train the SVM model, and evaluate its performance.
3.  Print the model's accuracy, for example: `Model Accuracy: 80.41%`
4.  Save the trained model as `loan_status_model.pkl` in the same folder.

-----

## 🛠️ Model and Data Details

### **Algorithm**

  * The classification model used is a **Support Vector Machine (SVM)** with a `linear` kernel, implemented via `sklearn.svm.SVC`.

### **Data Preprocessing**

The script performs several key preprocessing steps to prepare the data for the model:

  * Rows with any missing values are dropped.
  * Categorical string values are mapped to integers. Key mappings include:
      * **Loan\_Status**: `Y` → `1`, `N` → `0`
      * **Gender**: `Male` → `1`, `Female` → `0`
      * **Married**: `Yes` → `1`, `No` → `0`
      * **Education**: `Graduate` → `1`, `Not Graduate` → `0`
      * **Property\_Area**: `Urban` → `2`, `Semiurban` → `1`, `Rural` → `0`
      * **Dependents**: `3+` is mapped to `4`.

-----

## 📄 File Descriptions

  * `train_model.py`: The main Python script that contains the entire pipeline from data loading to model saving.
  * `train.csv`: The input dataset containing historical data on loan applications.
  * `loan_status_model.pkl`: The final, serialized SVM model object created by the script. This file can be loaded later to make predictions on new data.
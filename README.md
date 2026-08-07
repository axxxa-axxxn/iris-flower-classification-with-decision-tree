# 🌸 Iris Flower Classification with Decision Trees

A beginner-to-intermediate machine learning project that uses a **Decision Tree Classifier** to classify Iris flowers into three species: **Setosa, Versicolor, and Virginica**.

The project demonstrates the complete supervised learning workflow, including data preprocessing, train/test splitting, model training, evaluation, feature importance, decision tree visualization, and prediction on new flower measurements.

---

## 📌 Project Overview

The objective of this project is to build a machine learning classification model that predicts the species of an Iris flower based on four physical measurements:

* Sepal Length
* Sepal Width
* Petal Length
* Petal Width

The project uses a **Decision Tree Classifier** from Scikit-learn.

### Problem Type

**Classification**

### Machine Learning Algorithm

**Decision Tree Classifier**

### Dataset

**Iris Dataset**

### Target Classes

```text
Setosa
Versicolor
Virginica
```

---

## 🎯 Project Objectives

The main objectives of this project are:

* Understand classification problems
* Load and explore a machine learning dataset
* Handle categorical target values
* Perform train/test splitting
* Train a Decision Tree Classifier
* Evaluate classification performance
* Calculate Accuracy, Precision, Recall, and F1-Score
* Generate a classification report
* Create a confusion matrix
* Analyze feature importance
* Visualize the trained Decision Tree
* Predict the species of a new Iris flower

---

## 📊 Dataset

The project uses the classic **Iris dataset**, containing:

* **150 samples**
* **4 input features**
* **1 target variable**
* **3 flower classes**

### Features

| Feature        | Description         |
| -------------- | ------------------- |
| `sepal_length` | Length of the sepal |
| `sepal_width`  | Width of the sepal  |
| `petal_length` | Length of the petal |
| `petal_width`  | Width of the petal  |

### Target

```text
species
```

The target contains:

```text
setosa
versicolor
virginica
```

---

## 🧠 Machine Learning Workflow

```text
                Iris Dataset
                     │
                     ▼
               Load Dataset
                     │
                     ▼
             Data Exploration
                     │
                     ▼
           Separate X and y
                     │
                     ▼
             Label Encoding
                     │
                     ▼
             Train/Test Split
                     │
                     ▼
        Decision Tree Classifier
                     │
                     ▼
                  Training
                     │
                     ▼
                Prediction
                     │
          ┌──────────┼──────────┐
          ▼          ▼          ▼
       Accuracy   Precision    Recall
          │          │          │
          └──────────┼──────────┘
                     ▼
                  F1-Score
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
  Confusion Matrix      Classification Report
          │
          ▼
   Feature Importance
          │
          ▼
   Decision Tree Plot
          │
          ▼
    New Flower Prediction
```

---

## 🌳 Decision Tree Classifier

A Decision Tree is a supervised learning algorithm that makes predictions by learning a series of decision rules from the training data.

For example, the tree can learn rules based on petal measurements:

```text
Petal Length <= threshold?
        │
   ┌────┴────┐
  YES        NO
   │          │
Setosa     Continue
            │
        Petal Width?
```

The model used in this project is:

```python
DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)
```

The `max_depth=3` parameter helps control the complexity of the tree and reduce the risk of overfitting.

---

## 📈 Model Performance

The trained Decision Tree achieved the following results on the test set:

| Metric    |      Score |
| --------- | ---------: |
| Accuracy  | **96.67%** |
| Precision | **96.97%** |
| Recall    | **96.67%** |
| F1-Score  | **96.66%** |

### Classification Performance

| Class      | Precision | Recall | F1-Score |
| ---------- | --------: | -----: | -------: |
| Setosa     |      1.00 |   1.00 |     1.00 |
| Versicolor |      1.00 |   0.90 |     0.95 |
| Virginica  |      0.91 |   1.00 |     0.95 |

The model correctly classified most of the test samples, achieving an overall accuracy of approximately **96.67%**.

> Note: Model results can vary slightly depending on the train/test split and configuration.

---

## ⭐ Feature Importance

The Decision Tree identified the following feature importance values:

| Feature      |   Importance |
| ------------ | -----------: |
| Petal Length | **0.579077** |
| Petal Width  | **0.420923** |
| Sepal Width  | **0.000000** |
| Sepal Length | **0.000000** |

### Key Observation

The model relied primarily on:

```text
Petal Length
Petal Width
```

Together, these two features account for approximately **100% of the model's feature importance** in this trained tree.

This demonstrates that petal measurements are particularly useful for distinguishing Iris species in this model.

---

## 📁 Project Structure

```text
Iris-Flower-Classification-with-Decision-Trees/
│
├── dataset/
│   └── iris.csv
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── decision_tree.png
│   ├── feature_importance.png
│   ├── metrics.txt
│   └── predictions.csv
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📂 File Description

| File/Folder             | Description                                     |
| ----------------------- | ----------------------------------------------- |
| `dataset/`              | Contains the Iris dataset                       |
| `iris.csv`              | Dataset used for training and testing           |
| `notebooks/`            | Space for future experiments                    |
| `outputs/`              | Generated model results and visualizations      |
| `data_preprocessing.py` | Loads and prepares the dataset                  |
| `train_model.py`        | Creates and trains the Decision Tree            |
| `evaluate_model.py`     | Calculates metrics and generates visualizations |
| `predict.py`            | Predicts a new flower species                   |
| `main.py`               | Runs the complete machine learning pipeline     |
| `requirements.txt`      | Required Python libraries                       |
| `.gitignore`            | Files ignored by Git                            |
| `README.md`             | Project documentation                           |

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone <https://github.com/axxxa-axxxn/iris-flower-classification-with-decision-tree.git>
```

### 2. Navigate to the project

```bash
cd Iris-Flower-Classification-with-Decision-Trees
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

Run the complete project using:

```bash
python main.py
```

The program will:

1. Load the Iris dataset
2. Display dataset information
3. Prepare the data
4. Split the dataset into training and testing sets
5. Train the Decision Tree Classifier
6. Evaluate the model
7. Display classification metrics
8. Generate visualizations
9. Predict a new Iris flower

---

## 🔮 New Flower Prediction

The project includes a sample prediction using:

```text
Sepal Length : 5.1
Sepal Width  : 3.5
Petal Length : 1.4
Petal Width  : 0.2
```

The model predicts:

```text
SETOSA
```

You can modify these values in `main.py` to test the model with different flower measurements.

---

## 📊 Generated Outputs

After running the project, the following files are generated:

### Confusion Matrix

```text
outputs/confusion_matrix.png
```

Shows correctly and incorrectly classified samples for each Iris species.

### Decision Tree Visualization

```text
outputs/decision_tree.png
```

Displays the learned decision rules, including:

* Features
* Thresholds
* Gini impurity
* Number of samples
* Predicted classes

### Feature Importance

```text
outputs/feature_importance.png
```

Shows which features contributed most to the model's decisions.

### Metrics

```text
outputs/metrics.txt
```

Stores the model's evaluation metrics.

### Predictions

```text
outputs/predictions.csv
```

Contains the actual and predicted classes for the test samples.

---

## 🛠️ Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **Matplotlib**

---

## 📚 Concepts Demonstrated

This project covers several important machine learning concepts:

```text
Supervised Learning
        ↓
Classification
        ↓
Decision Trees
        ↓
Train/Test Split
        ↓
Label Encoding
        ↓
Model Training
        ↓
Predictions
        ↓
Accuracy
        ↓
Precision
        ↓
Recall
        ↓
F1-Score
        ↓
Confusion Matrix
        ↓
Feature Importance
        ↓
Model Visualization
```

---

## 🚀 Future Improvements

Possible improvements include:

* Hyperparameter tuning
* GridSearchCV
* Cross-validation
* Comparing different `max_depth` values
* Comparing Decision Tree with Logistic Regression
* Adding interactive predictions
* Building a Streamlit web application
* Deploying the trained model

---

## 👩‍💻 Author

**Ayela Ahsan**

Machine Learning Project

---
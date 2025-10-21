# 🧠 Breast Cancer Classification with SVM

A machine learning project using **Support Vector Machine (SVM)** to classify breast cancer tumors as **malignant** or **benign** based on cell nucleus features.

---

## 📊 Overview
This project uses the **Breast Cancer dataset** from `scikit-learn` to build and evaluate an SVM classifier.  
It demonstrates:
- Data exploration and preprocessing  
- Model training using different kernels (linear, polynomial, RBF)  
- Model evaluation using confusion matrix and classification report  
- Hyperparameter tuning with **GridSearchCV**

---

## 📁 Dataset
- **Source:** `sklearn.datasets.load_breast_cancer()`
- **Samples:** 569  
- **Features:** 30 numerical attributes describing cell nuclei  
- **Target:**  
  - `0`: Malignant  
  - `1`: Benign  

---

## ⚙️ Model
The model is built using **Support Vector Classifier (SVC)** from `sklearn.svm`.

Example training code:
```python
from sklearn.svm import SVC
model = SVC(kernel='rbf', C=1, gamma='scale')
model.fit(X_train, y_train)

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

#load the dataset
from sklearn.datasets import load_breast_cancer
cancer=load_breast_cancer()
print(cancer.keys())

#make the df
df_feat=pd.DataFrame(cancer['data'],columns=cancer['feature_names'])
print(df_feat.head(2))

#train split
from sklearn.model_selection import train_test_split
X=df_feat
y=cancer['target']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.33,random_state=101)

#train model
from sklearn.svm import SVC

model=SVC()
model.fit(X_train,y_train)
prediction=model.predict(X_test)

#see the results
from sklearn.metrics import classification_report,confusion_matrix

print(confusion_matrix(y_test,prediction))
print(classification_report(y_test,prediction))

#with the perfect parameters
from sklearn.model_selection import GridSearchCV
param_grid={
    'C':[0.1,1,10,100],
    'gamma':[1,0.1,0.01,0.001]
}

grid=GridSearchCV(SVC(),param_grid,verbose=3)
grid.fit(X_train,y_train)
grid_predictions=grid.predict(X_test)

print(confusion_matrix(y_test,grid_predictions))
print(classification_report(y_test,grid_predictions))
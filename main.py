import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

df=pd.read_csv('train.csv')
# print(df.head())     
# print(df.shape)
# print(df.isnull().sum())
df=df.dropna()
df.replace({"Loan_Status":{'N':0,'Y':1}},inplace=True) 
df=df.replace(to_replace='3+',value=4)
# sns.countplot(x='Education',hue='Loan_Status',data=df)
# plt.show()
df.replace({'Married':{'No':0,'Yes':1},'Gender':{'Male':1,'Female':0},'Self_Employed':{'No':0,'Yes':1},'Property_Area':{'Urban':2,'Rural':0,'Semiurban':1},'Education':{'Graduate':1,'Not Graduate':0}},inplace=True)
# print(df.head())
x=df.drop(columns=['Loan_ID','Loan_Status'])
y=df['Loan_Status']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=2, stratify=y)
model=svm.SVC(kernel='linear')
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
accuracy=accuracy_score(y_test,y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%") 
joblib.dump(model, 'loan_status_model.pkl')


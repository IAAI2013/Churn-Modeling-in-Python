import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv('Churn_Modelling.csv')
df.head()
df.info()
df.describe()

"""
Conclusion
1. Dataset Shape: (10000, 14)
2. NUmerical Features: 11
3. Categorical Features: 3
4. Null Values: None
"""

lb = LabelEncoder()

df['Geography'] = lb.fit_transform(df['Geography'])
df['Gender'] = lb.fit_transform(df['Gender'])
df

df.info()

"""Feature Selection"""
df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)
df.shape

"""Train Test Split"""
y = df.pop('Exited')
X = df

X.shape, y.shape

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

"""Feature Scaling"""
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

X_train


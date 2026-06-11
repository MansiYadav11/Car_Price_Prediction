import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
df=pd.read_csv(r"/kaggle/input/datasets/adhurimquku/ford-car-price-prediction/ford.csv")

df.head()
df.shape
df.info()
df.describe()
df.isnull().sum()

#EDA

sns.histplot(df['price'],bins=50,kde=True)

sns.heatmap(df.corr(numeric_only=True),annot=True)
sns.boxplot(data=df, x='year',y='price') # used
plt.xticks(rotation=90)
sns.scatterplot(data=df,x='mileage',y='price') # used
sns.boxplot(data=df,x='engineSize',y='price') # used
sns.boxplot(data=df,x='transmission',y='price') # no perfect correlation
sns.boxplot(data=df,x='fuelType',y='price') #used
sns.boxplot(data=df,x='model',y='price') # used
plt.xticks(rotation=90)
sns.scatterplot(data=df,x='tax',y='price') # used
sns.scatterplot(data=df,x='mpg',y='price') # used

X = df.drop(columns = ['price'],axis=1)
Y = df['price']

# Converting categorical to numeric
df.columns
X_one_encode = pd.get_dummies(X,columns=['model','transmission','fuelType'],drop_first=True)
X_one_encode=X_one_encode.astype(int)
X_one_encode

#label encoding

from sklearn.preprocessing import LabelEncoder

Xlable =X.copy()
label_encoders={}
columns = ['model','transmission','fuelType']


for col in columns:
    le=LabelEncoder()
    Xlable[col]= le.fit_transform(Xlable[col].astype(str))
    label_encoders[col]=le

Xlable

#for one hot encoding
from sklearn.preprocessing import StandardScaler
numerical_cols=['year','mileage','tax','mpg','engineSize']
scaler=StandardScaler()
X_one_encode[numerical_cols]=scaler.fit_transform(X_one_encode[numerical_cols])
X_one_encode

#for label encoding
#Xlable=scaler.fit_transform(Xlable)
Xlable.columns
Xlable[['model', 'year', 'transmission', 'mileage', 'fuelType', 'tax', 'mpg',
       'engineSize']]=scaler.fit_transform(Xlable[['model', 'year', 'transmission', 'mileage', 'fuelType', 'tax', 'mpg',
       'engineSize']])
Xlable

#dataframe with one hot encoding - MODEL
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

X_train, X_test, y_train, y_test = train_test_split(X_one_encode, Y, test_size=0.33, random_state=0)
model = LinearRegression()
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
y_pred
y_test

r2=r2_score(y_test,y_pred)
r2
n=X_test.shape[0]
p=X_test.shape[1]
adjusted_r2=1-((1-r2)*(n-1))/(n-p-1)
adjusted_r2

#dataframe with label encoding - MODEL
X_train, X_test, y_train, y_test = train_test_split(Xlabel, Y, test_size=0.33, random_state=0)
model2 = LinearRegression()
model2.fit(X_train,y_train)
y_pred=model2.predict(X_test)
y_pred
y_test

r2=r2_score(y_test,y_pred)
r2
n=X_test.shape[0]
p=X_test.shape[1]
adjusted_r2=1-((1-r2)*(n-1))/(n-p-1)
adjusted_r2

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

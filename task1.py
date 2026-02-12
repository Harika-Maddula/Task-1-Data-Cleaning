import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler


df = pd.read_csv("titanic.csv")


print(df.info())
print(df.isnull().sum())


df['Age'].fillna(df['Age'].mean(), inplace=True)
df['Fare'].fillna(df['Fare'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)


df.drop(columns=['Cabin'], inplace=True)


df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)


scaler = StandardScaler()
df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])


plt.boxplot(df['Fare'])
plt.title("Fare Outliers")
plt.show()


df.to_csv("cleaned_titanic.csv", index=False)

print("Data Cleaning & Preprocessing Completed Successfully!")

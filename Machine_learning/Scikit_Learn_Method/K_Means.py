import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("https://raw.githubusercontent.com/codebasics/py/refs/heads/master/ML/13_kmeans/income.csv")
###add third column on the data as example
rng = np.random.default_rng(42)
spending = (rng.normal(10000,100,22)).round(2)
df = df.drop(columns =["Name"])
df["Spending"] = spending


scaler = StandardScaler()
df[["Age_S","Income($)_S","Spending_S"]] = scaler.fit_transform(df[["Age","Income($)","Spending"]])


'''
### Find the number of clusters K
def Optimize_k_means(data , max_k):
    means = []
    insta = []
    for k in range(1,max_k):
        Kmeans = KMeans(n_clusters=k)
        Kmeans.fit(data)

        means.append(k)
        insta.append(Kmeans.inertia_)
    fig = plt.subplots(figsize =(10 , 5))
    plt.plot(means , insta , "o-")
    plt.xlabel("means")
    plt.ylabel("inertia")
    plt.grid(True)
    plt.show()
print(Optimize_k_means(df[["Age_S","Income($)_S","Spending_S"]] , 10))
'''
### Now back to the data
for i in range(1,7):
 kmeans = KMeans(n_clusters=i)
 kmeans.fit(df[["Age_S","Income($)_S","Spending_S"]])
 df[f"kmeans_{i}"] = kmeans.labels_

### The Plot for the data
figure , axes = plt.subplots(2,3,subplot_kw = {"projection":"3d"})
for ax , i in zip(axes.flat , range(1,7)):
  ax.scatter(df["Age"],df["Income($)"],df["Spending"], c = df[f"kmeans_{i}"])
  ax.set_title(f"k={i}")
figure.suptitle("K-Means on Age, Income and Spending")  
plt.show()

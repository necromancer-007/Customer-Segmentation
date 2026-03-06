import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

data = pd.read_csv("/content/Major Project.csv", skiprows=1)

x = data[["Age", "Annual_Income", "Spending_Score"]]

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

model = KMeans(n_clusters=5, random_state=42)
model.fit(x_scaled)

data["Cluster"] = model.labels_

score = silhouette_score(x_scaled, model.labels_)
print("Silhouette Score:", score)

plt.scatter(data["Annual_Income"], data["Spending_Score"], c=data["Cluster"])
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segments")
plt.show()

centers = scaler.inverse_transform(model.cluster_centers_)
centers_df = pd.DataFrame(centers, columns=["Age", "Annual_Income", "Spending_Score"])
print(centers_df)

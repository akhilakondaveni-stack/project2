# Project 2 - Data Classification Using AI
# Iris Dataset - KNN Classifier
# Done by: [Your Name] | DecodeLabs Internship 2026

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------------------------------------------------------
# Step 1: Load the dataset
# -------------------------------------------------------

iris = load_iris()

# converting to dataframe so its easier to work with
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target

print("First 5 rows of dataset:")
print(df.head())
print()
print("Shape of dataset:", df.shape)
print()
print("Checking for null values:")
print(df.isnull().sum())
print()
print("Basic statistics:")
print(df.describe())

# -------------------------------------------------------
# Step 2: Some basic EDA (Exploratory Data Analysis)
# -------------------------------------------------------

print("\nClass distribution:")
print(df['species'].value_counts())
# all 3 classes have 50 samples each so its balanced - nice!

# pairplot to see how features relate to each other
sns.pairplot(pd.DataFrame(iris.data, columns=iris.feature_names).assign(species=iris.target_names[iris.target]),
             hue='species')
plt.suptitle("Pairplot of Iris Features", y=1.02)
plt.tight_layout()
plt.savefig("pairplot.png", dpi=120, bbox_inches='tight')
plt.close()
print("\nSaved pairplot!")

# correlation heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("heatmap.png", dpi=120, bbox_inches='tight')
plt.close()
print("Saved heatmap!")

# -------------------------------------------------------
# Step 3: Preprocessing - scaling features
# -------------------------------------------------------

X = df.drop('species', axis=1)
y = df['species']

# splitting 80-20 as mentioned in project requirements
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Testing samples:  {X_test.shape[0]}")

# scaling the data (important for KNN since it uses distance)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# -------------------------------------------------------
# Step 4: Training the model (Random Forest)
# -------------------------------------------------------

# i also tried KNN first but random forest gave better results
# knn = KNeighborsClassifier(n_neighbors=5)
# knn.fit(X_train_sc, y_train)


model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train_sc, y_train)


print("\nModel training done!")

# -------------------------------------------------------
# Step 5: Predictions and Evaluation
# -------------------------------------------------------

y_pred = model.predict(X_test_sc)

acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120, bbox_inches='tight')
plt.close()
print("Saved confusion matrix!")

# -------------------------------------------------------
# Step 6: Feature Importance
# -------------------------------------------------------

error_rates = []
for k in range(1, 21):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_sc, y_train)
    error_rates.append(1 - accuracy_score(y_test, knn.predict(X_test_sc)))

plt.figure(figsize=(7, 4))
plt.plot(range(1, 21), error_rates, marker='o', color='steelblue')
plt.title("Error Rate vs K Value")
plt.xlabel("K")
plt.ylabel("Error Rate")
plt.tight_layout()
plt.savefig("elbow_k.png", dpi=120, bbox_inches='tight')
plt.close()


# petal length and width are clearly the most important - makes sense

# -------------------------------------------------------
# Step 7: Testing on new data (sample predictions)
# -------------------------------------------------------

# made up some sample flowers to test the model
sample_flowers = np.array([
    [5.1, 3.5, 1.4, 0.2],  # should be setosa
    [6.7, 3.0, 5.2, 2.3],  # should be virginica
    [5.8, 2.7, 4.1, 1.0],  # should be versicolor
])

sample_scaled = scaler.transform(sample_flowers)
predictions   = model.predict(sample_scaled)

print("\n--- Sample Predictions ---")
for i, pred in enumerate(predictions):
    print(f"Flower {i+1}: {iris.target_names[pred]}")

print("\nProject 2 complete!")
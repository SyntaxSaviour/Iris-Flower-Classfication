import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load the dataset
df = pd.read_csv('data/IRIS.csv')

# Prepare the data
X = df.drop('species', axis=1)  # Features
y = df['species']               # Target

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train K-Nearest Neighbors classifier (best performing model)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Make predictions
y_pred = knn.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"K-Nearest Neighbors Classifier Results:")
print(f"Accuracy: {accuracy:.4f}")
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

# Example prediction for a new flower
# Sample input: [sepal_length, sepal_width, petal_length, petal_width]
sample_flower = [[5.1, 3.5, 1.4, 0.2]]  # Typical Setosa measurements
prediction = knn.predict(sample_flower)
print(f"\nExample Prediction:")
print(f"For a flower with measurements [5.1, 3.5, 1.4, 0.2]:")
print(f"Predicted species: {prediction[0]}")
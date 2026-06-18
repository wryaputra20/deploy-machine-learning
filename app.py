from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import pickle

iris = load_iris()

X = iris.data
y = iris.target

model = RandomForestClassifier()
model.fit(X, y)

pickle.dump(model, open("iris_model.pkl", "wb"))

print("Model berhasil disimpan")
# 🌸 Iris Species Classifier — KNN Interactive Demo

An interactive, in-browser demo of a K-Nearest Neighbors (KNN) classification model trained on the classic Iris flower dataset. Built as part of the **DecodeLabs Industrial Training Kit — Project 2: Data Classification Using AI**.

**[Live Demo →](https://abdulhadi0-byte.github.io/iris-knn-demo/)**

![accuracy](https://img.shields.io/badge/accuracy-~96%25-brightgreen) ![license](https://img.shields.io/badge/license-MIT-blue)

---

## What this is

A web-based recreation of a supervised machine learning pipeline that classifies Iris flowers into one of three species — **Setosa**, **Versicolor**, or **Virginica** — based on four physical measurements (sepal length, sepal width, petal length, petal width).

The original model was built in Python with `scikit-learn` (KNN + `StandardScaler`), achieving ~96.7% test accuracy. This demo reimplements the same logic in vanilla JavaScript so anyone can interact with it directly in a browser — no install required.

## How it works

1. **Standardization** — All 150 training samples are scaled to mean = 0, variance = 1 (matching `StandardScaler` in scikit-learn), so no single feature dominates the distance calculation.
2. **Distance calculation** — When you move a slider, your input point is standardized the same way, then compared to all 150 training points using Euclidean distance.
3. **Voting** — The K nearest neighbors (you control K, 1–15) vote on a species by majority. The result updates live.
4. **Visualization** — A scatter plot (petal length vs. petal width) shows where your point lands relative to real flowers, with the K nearest neighbors highlighted.

## Features

- 🎛️ Live sliders for all 4 features
- 🔢 Adjustable K (number of neighbors)
- 🎲 Random input generator
- 📊 Real-time scatter plot with neighbor highlighting
- 🌑 Dark, minimal UI — no build step, single HTML file

## Tech stack

- Vanilla JavaScript (KNN implemented from scratch, no ML libraries)
- HTML5 Canvas for the scatter plot
- Tailwind CSS (via CDN) for styling

## Running locally

No build step needed — it's a single static file.

```bash
git clone https://github.com/abdulhadi0-byte/iris-knn-demo.git
cd iris-knn-demo
open index.html   # or just double-click it
```

## Background: the original Python model

The Python version of this project (`scikit-learn` + `pandas`) follows the standard supervised learning pipeline:

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)
scaler = StandardScaler().fit(X_train)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(scaler.transform(X_train), y_train)
```

Full script and confusion matrix are included in this repo (if added — see `iris_classifier.py`).

## Dataset

[Fisher's Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) — 150 samples, 3 balanced classes, 4 features. One of the most widely used beginner datasets in machine learning.

## Author

**Abdul Hadi** — CS student, UMT Lahore
[GitHub](https://github.com/abdulhadi0-byte)

## License

MIT — see [LICENSE](LICENSE).

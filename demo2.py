from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np

# Load dữ liệu Iris
from sklearn import datasets
iris = datasets.load_iris()


#code hiện thị dữ liệu
# import pandas as pd

# df = pd.DataFrame(
#     iris.data,
#     columns=iris.feature_names
# )

# df["target"] = iris.target
# df["class"] = [iris.target_names[i] for i in iris.target]

# print(df.sample(10))


# Chỉ lấy 2 đặc trưng: petal length và petal width
X = iris.data[:, [2, 3]]
y = iris.target

# Chỉ lấy 2 lớp đầu tiên
X = X[y != 2]
y = y[y != 2]

# Chia dữ liệu train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Tạo mô hình SVM với Linear Kernel
model = SVC(kernel='linear', C=1.0)

# Huấn luyện
model.fit(X_train, y_train)

# Dự đoán
y_pred = model.predict(X_test)

# Độ chính xác
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
 # =========================
# TẠO VÙNG VẼ
# =========================

x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

# Dự đoán vùng
Z = model.predict(
    np.c_[xx.ravel(), yy.ravel()]
)

Z = Z.reshape(xx.shape)

# Vẽ vùng phân loại
plt.contourf(
    xx,
    yy,
    Z,
    alpha=0.3
)

# =========================
# TRAINING DATA
# =========================

plt.scatter(
    X_train[:, 0],
    X_train[:, 1],
    c=y_train,
    marker='o',
    edgecolors='k',
    s=50,
    label='Training Data'
)

# =========================
# TESTING DATA
# =========================

plt.scatter(
    X_test[:, 0],
    X_test[:, 1],
    c=y_test,
    marker='X',
    edgecolors='k',
    s=80,
    label='Testing Data'
)

# =========================
# DECISION BOUNDARY + MARGIN
# =========================

w = model.coef_[0]
b = model.intercept_[0]

x_plot = np.linspace(x_min, x_max, 300)

# Decision Boundary
decision_boundary = -(w[0] * x_plot + b) / w[1]

# Margin +1
margin_positive = -(w[0] * x_plot + b - 1) / w[1]

# Margin -1
margin_negative = -(w[0] * x_plot + b + 1) / w[1]

# Decision Boundary
plt.plot(
    x_plot,
    decision_boundary,
    'k-',
    linewidth=2,
    label='Decision Boundary'
)

# Margin
plt.plot(
    x_plot,
    margin_positive,
    'k--',
    linewidth=1.5,
    label='Margin'
)

plt.plot(
    x_plot,
    margin_negative,
    'k--',
    linewidth=1.5
)

# =========================
# SUPPORT VECTORS
# =========================

plt.scatter(
    model.support_vectors_[:, 0],
    model.support_vectors_[:, 1],
    s=180,
    facecolors='none',
    edgecolors='black',
    linewidths=2,
    label='Support Vector'
)

# =========================
# HIỂN THỊ
# =========================

plt.xlabel("Petal Length")
plt.ylabel("Petal Width")

plt.title("SVM Classification - Iris Dataset")

plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)

plt.legend()

plt.show()


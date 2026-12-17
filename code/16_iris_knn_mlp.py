# Hoat dong slide: demo phan loai hoa Iris, so sanh k-NN va MLP tren tap kiem tra
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix

df = pd.read_csv("data/iris.csv")
X, y = df.iloc[:, :4].to_numpy(), df["nhan"].to_numpy()
mk = {"k-NN (k=5)": lambda: KNeighborsClassifier(5),
      "MLP (10,)": lambda: make_pipeline(StandardScaler(),
                    MLPClassifier((10,), max_iter=2000, random_state=0))}

print("== Chia 70/30, random_state=42 (giong 04_knn_scratch.py) ==")
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
for n, f in mk.items():
    m = f().fit(X_tr, y_tr); p = m.predict(X_te)
    print(f"{n:11s} train={m.score(X_tr, y_tr):.3f} test={m.score(X_te, y_te):.3f}"
          f" ({(p == y_te).sum()}/{len(y_te)} dung)")
    print(confusion_matrix(y_te, p))

print("\n== Lap lai 20 lan chia ngau nhien (test 30%) de danh gia do on dinh ==")
acc = {n: [] for n in mk}
for s in range(20):
    a, b, c, d = train_test_split(X, y, test_size=0.3, random_state=s, stratify=y)
    for n, f in mk.items(): acc[n].append(f().fit(a, c).score(b, d))
for n, v in acc.items(): print(f"{n:11s} test trung binh={np.mean(v):.3f} +- {np.std(v):.3f}")

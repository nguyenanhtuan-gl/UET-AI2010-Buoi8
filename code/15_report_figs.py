import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

# 1. Hoi quy tuyen tinh + gradient descent
df = pd.read_csv("data/diem_thi.csv"); x, y = df["gio_hoc"].to_numpy(), df["diem"].to_numpy()
w, b, hist = 0.0, 0.0, []
for _ in range(2000):
    e = w*x+b-y; hist.append(np.mean(e**2)); w -= 0.01*2*np.mean(e*x); b -= 0.01*2*np.mean(e)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(x, y, s=18); xs = np.linspace(0.5, 9, 50); ax[0].plot(xs, w*xs+b, "r")
ax[0].set(xlabel="Giờ học", ylabel="Điểm", title=f"Gradient descent: w={w:.2f}, b={b:.2f}")
ax[1].plot(hist); ax[1].set(xlabel="Epoch", ylabel="MSE", title="Hàm mất mát", yscale="log")
plt.tight_layout(); plt.savefig("figures/02_gradient_descent.png", dpi=120); plt.close()

# 2. k-means
X = pd.read_csv("data/khach_hang.csv").to_numpy(); rng = np.random.default_rng(0)
C = X[rng.choice(len(X), 3, replace=False)]
for _ in range(50):
    lab = ((X[:, None]-C[None])**2).sum(2).argmin(1); nC = np.array([X[lab==j].mean(0) for j in range(3)])
    if np.allclose(nC, C): break
    C = nC
plt.figure(figsize=(5, 4)); plt.scatter(*X.T, c=lab, s=15); plt.scatter(*C.T, c="k", marker="X", s=120)
plt.xlabel("Thu nhập"); plt.ylabel("Điểm chi tiêu"); plt.title("k-means (k=3)")
plt.tight_layout(); plt.savefig("figures/06_kmeans.png", dpi=120); plt.close()

# 3. Ranh gioi quyet dinh tren moons
Xm, ym = make_moons(400, noise=0.25, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(Xm, ym, test_size=0.3, random_state=0)
ms = {"Logistic": LogisticRegression(), "k-NN (k=5)": KNeighborsClassifier(5),
      "Cây (depth=4)": DecisionTreeClassifier(max_depth=4, random_state=0),
      "MLP (16,16)": MLPClassifier((16, 16), max_iter=2000, random_state=0)}
gx, gy = np.meshgrid(np.linspace(-2, 3, 200), np.linspace(-1.5, 2, 200))
fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
for a, (n, m) in zip(axs, ms.items()):
    m.fit(Xtr, ytr); z = m.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    a.contourf(gx, gy, z, alpha=.25); a.scatter(*Xte.T, c=yte, s=10, edgecolor="k", lw=.3)
    a.set_title(f"{n}: test={m.score(Xte, yte):.3f}")
plt.tight_layout(); plt.savefig("figures/11_moons.png", dpi=120); plt.close()

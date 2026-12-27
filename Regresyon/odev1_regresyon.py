"""
Ödev 1 - Bir Regresyon Probleminde Ağ Meta Parametrelerinin Ağ Performansına Etkisi
Hedef: y = 1 + sin(pi*p/4), -2 <= p <= 2
Her model 300 epoch, random seed = 16 (okul numarasının son 2 hanesi)
Deneyler sırayla yapılır; her tablonun en iyi (en düşük MSE) değeri sonraki tabloya aktarılır.
"""
import os, time, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 16
EPOCHS = 300
BATCH = 1            # her örnekten sonra ağırlık güncellemesi (online öğrenme)
OUT = "sonuclar"
os.makedirs(OUT, exist_ok=True)

p = np.arange(-2, 2 + 1e-9, 0.1).reshape(-1, 1).astype("float32")   # 41 örnek
y = (1 + np.sin(np.pi * p / 4)).astype("float32")

ACT = {"Lineer": "linear", "Sigmoid": "sigmoid", "Hiperbolik Tanjant": "tanh",
       "ReLU": "relu", "LeakyReLU": "leaky_relu", "ELU": "elu", "SİLU": "silu"}

def make_opt(name, lr):
    return {"SGD": keras.optimizers.SGD, "RMSProp": keras.optimizers.RMSprop,
            "ADAM": keras.optimizers.Adam}[name](learning_rate=lr)

def make_init(dist):
    if dist == "normal":
        return keras.initializers.RandomNormal(seed=SEED)
    return keras.initializers.RandomUniform(seed=SEED)

class Rec(keras.callbacks.Callback):
    """Her epoch sonunda MSE ve R2 kaydeder; süreye kendi maliyetini katmaz."""
    def on_train_begin(self, logs=None):
        self.mse, self.r2, self.overhead = [], [], 0.0
    def on_epoch_end(self, epoch, logs=None):
        t = time.perf_counter()
        out = self.model(p, training=False).numpy()
        m = float(np.mean((y - out) ** 2))
        v = float(np.sum((y - y.mean()) ** 2))
        self.mse.append(m)
        self.r2.append(1 - float(np.sum((y - out) ** 2)) / v)
        self.overhead += time.perf_counter() - t

def run(act, lr, opt, dist, n_layers, n_neurons):
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    layers = [keras.layers.Input(shape=(1,))]
    for _ in range(n_layers):
        layers.append(keras.layers.Dense(n_neurons, activation=ACT[act],
                      kernel_initializer=make_init(dist)))
    layers.append(keras.layers.Dense(1, activation="linear",
                  kernel_initializer=make_init(dist)))
    model = keras.Sequential(layers)
    model.compile(optimizer=make_opt(opt, lr), loss="mse")
    rec = Rec()
    t0 = time.perf_counter()
    model.fit(p, y, epochs=EPOCHS, batch_size=BATCH, shuffle=True, verbose=0, callbacks=[rec])
    sure = time.perf_counter() - t0 - rec.overhead
    out = model(p, training=False).numpy()
    mse = float(np.mean((y - out) ** 2))
    r2 = 1 - float(np.sum((y - out) ** 2)) / float(np.sum((y - y.mean()) ** 2))
    if not np.isfinite(mse):
        mse, r2 = float("inf"), float("-inf")
    return dict(mse=mse, r2=r2, sure=sure, hist_mse=rec.mse, hist_r2=rec.r2, out=out.flatten().tolist())

def plots(res, tag, title):
    e = np.arange(1, EPOCHS + 1)
    plt.figure(figsize=(6, 3.6)); plt.semilogy(e, np.maximum(res["hist_mse"], 1e-12))
    plt.xlabel("Epoch"); plt.ylabel("MSE (log)"); plt.title("Epoch / MSE - " + title); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{OUT}/{tag}_mse.png", dpi=150); plt.close()
    plt.figure(figsize=(6, 3.6)); plt.plot(p, y, "o-", label="Hedef", ms=3); plt.plot(p, res["out"], "s--", label="Çıkış", ms=3)
    plt.xlabel("p"); plt.ylabel("y"); plt.title("Hedef - Çıkış (300. epoch) - " + title); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{OUT}/{tag}_hedef_cikis.png", dpi=150); plt.close()
    plt.figure(figsize=(6, 3.6)); plt.plot(e, res["hist_r2"])
    plt.xlabel("Epoch"); plt.ylabel("R2"); plt.title("Epoch / R2 - " + title); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{OUT}/{tag}_r2.png", dpi=150); plt.close()

base = dict(act="Lineer", lr=0.1, opt="SGD", dist="normal", n_layers=1, n_neurons=2)
tablolar = [
    ("act",       "Aktivasyon fonksiyonlarının değişimi", list(ACT)),
    ("lr",        "Öğrenme oranının değişimi", [0.1, 0.01, 0.001]),
    ("opt",       "Öğrenme oranı ayar yönteminin değişimi", ["SGD", "RMSProp", "ADAM"]),
    ("dist",      "Başlangıç değerlerinin olasılık dağılımının değişimi", ["normal", "uniform"]),
    ("n_layers",  "Gizli katman sayısının değişimi", [1, 2, 5, 10, 20]),
    ("n_neurons", "Gizli katmandaki nöron sayısının değişimi", [2, 5, 10, 20, 50]),
]

cur = dict(base)
rapor = []
for i, (key, baslik, degerler) in enumerate(tablolar, 1):
    sabit = {k: v for k, v in cur.items() if k != key}
    rows = []
    for d in degerler:
        cfg = dict(cur); cfg[key] = d
        r = run(**cfg)
        rows.append(dict(deger=d, **{k: r[k] for k in ("mse", "r2", "sure")}, _r=r))
        print(f"Tablo {i} | {key}={d} | MSE={r['mse']:.6f} R2={r['r2']:.4f} sure={r['sure']:.1f}s", flush=True)
    best = min(rows, key=lambda x: x["mse"])
    plots(best["_r"], f"tablo{i}", f"{key}={best['deger']}")
    cur[key] = best["deger"]
    rapor.append(dict(no=i, baslik=baslik, key=key, sabit=sabit, en_iyi=best["deger"],
                      satirlar=[{k: v for k, v in r.items() if k != "_r"} for r in rows]))
    json.dump(rapor, open(f"{OUT}/sonuclar.json", "w"), ensure_ascii=False, indent=1)
print("En iyi nihai yapı:", cur)

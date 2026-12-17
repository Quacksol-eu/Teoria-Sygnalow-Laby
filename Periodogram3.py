import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch


def periodogram_averaging(x, w, Nfft, R):
  x = np.asarray(x, dtype=float)
  w = np.asarray(w, dtype=float)
  L = len(w)
  step = L - R

  if step <= 0:
    raise ValueError(
        f"Błąd: Zakładka R ({R}) musi być mniejsza niż długość okna L ({L})!"
    )

  K = (len(x) - L) // step + 1
  if K <= 0:
    raise ValueError("Sygnał jest za krótki dla podanej długości okna.")

  U = np.sum(w**2) / L
  half_len = Nfft // 2 + 1
  Ik_sum = np.zeros(half_len)

  for r in range(K):
    start = r * step
    x_w = x[start : start + L] * w
    X = np.fft.fft(x_w, n=Nfft)
    Ir = (1 / (L * U)) * np.abs(X) ** 2
    Ik_sum += Ir[:half_len]

  Ik = Ik_sum / K
  om = np.arange(half_len) * (2 * np.pi / Nfft)
  return Ik, om


# 1. Parametryzacja
N = 1000
A = 1.0
omega = 0.1
sigma = 1.5
Nfft = 1024

np.random.seed(42)
phi = np.random.uniform(0, 2 * np.pi)
n = np.arange(N)
x = A * np.cos(omega * n + phi) + np.random.normal(0, sigma, N)

# Obliczenie czystego FFT (moduł widma) dla całego sygnału
w_full = np.hamming(N)
X_full = np.fft.fft(x * w_full, n=Nfft)
half_len = Nfft // 2 + 1
fft_magnitude = np.abs(X_full[:half_len]) / N
om_fft = np.arange(half_len) * (2 * np.pi / Nfft)

configs = [
    ("Prostokątne (L=128, R=0)", np.ones(128), 0),
    ("Prostokątne (L=256, R=128)", np.ones(256), 128),
    ("Hamming (L=128, R=64)", np.hamming(128), 64),
    ("Hamming (L=256, R=192)", np.hamming(256), 192),
]

# 2. Obliczenia i 3. Wizualizacja (Wszystko w jednym wykresie: Czas -> FFT -> Uśrednione periodogramy)
fig, axes = plt.subplots(len(configs) + 2, 1, figsize=(8, 14))

# 1. Wykres sygnału w czasie
axes[0].plot(n, x, color="tab:purple", linewidth=1)
axes[0].set_title("Sygnał w dziedzinie czasu x[n]")
axes[0].set_xlabel("Numer próbki n")
axes[0].set_ylabel("Amplituda")
axes[0].grid(True, linestyle=":", alpha=0.7)

# 2. Wykres czystego FFT (moduł)
axes[1].plot(om_fft, fft_magnitude, color="tab:green", linewidth=1.2)
axes[1].axvline(omega, color="r", linestyle=":", alpha=0.8, label="$\\omega = 0.1$")
axes[1].set_title("Czyste FFT (Widmo Amplitudowe)")
axes[1].set_xlabel("Częstotliwość $\\omega$ [rad]")
axes[1].set_ylabel("$|X(\\omega)|$")
axes[1].set_xlim([0, 0.6])
axes[1].grid(True, linestyle=":", alpha=0.7)
axes[1].legend(loc="upper right")

# 3. Wykresy uśrednionych periodogramów
for i, (title, w, R) in enumerate(configs, start=2):
  ax = axes[i]
  Ik, om = periodogram_averaging(x, w, Nfft, R)

  f_sp, Pxx_sp = welch(
      x,
      window=w,
      noverlap=R,
      nfft=Nfft,
      return_onesided=True,
      scaling="density",
      detrend=False,
  )
  om_sp = f_sp * 2 * np.pi

  ax.plot(om, Ik, label="okresowa averaging", linewidth=1.3)
  ax.plot(om_sp, Pxx_sp / 2, "--", label="scipy welch (Pxx / 2)", linewidth=1.2)
  ax.axvline(omega, color="r", linestyle=":", alpha=0.8, label="$\\omega = 0.1$")
  ax.set_title(title)
  ax.set_xlabel("Częstotliwość $\\omega$ [rad]")
  ax.set_ylabel("$\\hat{I}[k]$")
  ax.set_xlim([0, 0.6])
  ax.grid(True, linestyle=":", alpha=0.7)
  ax.legend(loc="upper right")

plt.tight_layout()
plt.show()
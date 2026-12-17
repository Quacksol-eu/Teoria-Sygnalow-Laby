import matplotlib.pyplot as plt
import numpy as np
from statsmodels.datasets import sunspots


def periodogram_lab(x, w, Nfft):
  L = len(w)
  x_w = np.zeros(Nfft)
  x_w[:L] = x[:L] * w

  U = np.sum(w**2) / L
  X = np.fft.fft(x_w)
  Ik = (1 / (L * U)) * np.abs(X) ** 2
  om = np.arange(Nfft) * (2 * np.pi / Nfft)

  # Widmo jednostronne [0, pi]
  half = Nfft // 2 + 1
  return Ik[:half], om[:half]


data = sunspots.load_pandas().data
x = data['SUNACTIVITY'].values
x = x - np.mean(x)  # Usunięcie składowej stałej

L = len(x)
Nfft = 4096

windows = [
    ("Okno prostokątne", np.ones(L)),
    ("Okno Hann", np.hanning(L)),
    ("Okno Hamminga", np.hamming(L)),
]

fig, axes = plt.subplots(3, 1, figsize=(8, 10))

for ax, (name, w) in zip(axes, windows):
  Ik, om = periodogram_lab(x, w, Nfft)

  # Estymacja okresu (maksimum widma dla omega > 0.1)
  valid = om > 0.1
  peak_idx = np.argmax(Ik[valid])
  peak_om = om[valid][peak_idx]
  period = (2 * np.pi) / peak_om

  ax.plot(om, Ik, color='b', linewidth=1.2)
  ax.set_title(
      f"{name} | Szacowany okres: {period:.2f} lat ($\\omega$ ="
      f" {peak_om:.4f} rad)"
  )
  ax.set_xlabel("Częstotliwość $\\omega$ [rad/próbka]")
  ax.set_ylabel("$I[k]$")
  ax.grid(True, linestyle=":", alpha=0.7)
  ax.set_xlim([0, np.pi])

plt.tight_layout()
plt.show()
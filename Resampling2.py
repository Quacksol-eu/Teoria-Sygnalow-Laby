import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

# Parametry sygnału zgodnie z zadaniem
N = 200
Fs = 2000.0
F0 = 100.0

Fs1 = 750.0
Fs2 = 3500.0

# Generowanie sygnału wielotonowego (wzór 9.2)
n = np.arange(N)
t = n / Fs
x = (
    np.cos(2 * np.pi * (F0 / Fs) * n)
    + np.cos(2 * np.pi * (2.5 * F0 / Fs) * n)
    + np.cos(2 * np.pi * (4.5 * F0 / Fs) * n)
)

# 1. Resampling w dół (Downsampling: 2000 Hz -> 750 Hz)
up1, down1 = 3, 8
x_res1 = signal.resample_poly(x, up1, down1)
N1 = len(x_res1)
t1 = np.arange(N1) / Fs1

# 2. Resampling w górę (Upsampling: 2000 Hz -> 3500 Hz)
up2, down2 = 7, 4
x_res2 = signal.resample_poly(x, up2, down2)
N2 = len(x_res2)
t2 = np.arange(N2) / Fs2

# Obliczanie widm (FFT)
freqs = np.fft.rfftfreq(N, d=1.0 / Fs)
X_fft = np.abs(np.fft.rfft(x)) / N * 2

freqs1 = np.fft.rfftfreq(N1, d=1.0 / Fs1)
X_res1_fft = np.abs(np.fft.rfft(x_res1)) / N1 * 2

freqs2 = np.fft.rfftfreq(N2, d=1.0 / Fs2)
X_res2_fft = np.abs(np.fft.rfft(x_res2)) / N2 * 2

# Rysowanie wykresów
fig = plt.figure(figsize=(14, 15))
gs = fig.add_gridspec(3, 2)

# 1. Oryginalny sygnał
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(t, x, "b-", linewidth=1.2)
ax1.set_title(f"1. Sygnał oryginalny (Fs = {int(Fs)} Hz)")
ax1.set_xlabel("Czas [s]")
ax1.grid(True)

# 2. Widmo oryginalne (skala do Fs / 2 = 1000 Hz)
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(freqs, X_fft, "b-", linewidth=1.2)
ax2.set_title("2. Widmo: Sygnał oryginalny")
ax2.set_xlabel("Częstotliwość [Hz]")
ax2.set_xlim(0, Fs / 2)
ax2.grid(True)

# 3. Sygnał po downsamplingu
ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(t1, x_res1, "r-", linewidth=1.2)
ax3.set_title(f"3. Sygnał po resamplingu w dół (Fs1 = {int(Fs1)} Hz)")
ax3.set_xlabel("Czas [s]")
ax3.grid(True)

# 4. Widmo po downsamplingu (skala do Fs1 / 2 = 375 Hz)
ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(freqs1, X_res1_fft, "r-", linewidth=1.2)
ax4.set_title("4. Widmo: Downsampling")
ax4.set_xlabel("Częstotliwość [Hz]")
ax4.set_xlim(0, Fs1 / 2)
ax4.grid(True)

# 5. Sygnał po upsamplingu
ax5 = fig.add_subplot(gs[2, 0])
ax5.plot(t2, x_res2, "g-", linewidth=1.2)
ax5.set_title(f"5. Sygnał po resamplingu w górę (Fs2 = {int(Fs2)} Hz)")
ax5.set_xlabel("Czas [s]")
ax5.grid(True)

# 6. Widmo po upsamplingu (skala do Fs2 / 2 = 1750 Hz)
ax6 = fig.add_subplot(gs[2, 1])
ax6.plot(freqs2, X_res2_fft, "g-", linewidth=1.2)
ax6.set_title("6. Widmo: Upsampling")
ax6.set_xlabel("Częstotliwość [Hz]")
ax6.set_xlim(0, Fs2 / 2)
ax6.grid(True)

plt.tight_layout()
plt.show()
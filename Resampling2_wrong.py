import matplotlib.pyplot as plt
import numpy as np

N = 300
Fs = 2000.0
F0 = 100.0
Fs1 = 750.0

L = 3
M = 8

n = np.arange(N)
t = n / Fs
x = (
    np.cos(2 * np.pi * (F0 / Fs) * n)
    + np.cos(2 * np.pi * (2.5 * F0 / Fs) * n)
    + np.cos(2 * np.pi * (4.5 * F0 / Fs) * n)
)

x_up = np.zeros(len(x) * L)
x_up[::L] = x

x_res1 = x_up[::M]

N1 = len(x_res1)
t1 = np.arange(N1) / Fs1

freqs = np.fft.rfftfreq(N, d=1.0 / Fs)
X_fft = np.abs(np.fft.rfft(x)) / N * 2

freqs1 = np.fft.rfftfreq(N1, d=1.0 / Fs1)
X_res1_fft = np.abs(np.fft.rfft(x_res1)) / N1 * 2

fig, axs = plt.subplots(2, 2, figsize=(14, 8))

axs[0, 0].plot(t, x, "b-", linewidth=1.2)
axs[0, 0].set_title(f"1. Sygnał oryginalny (Fs = {int(Fs)} Hz)")
axs[0, 0].set_xlabel("Czas [s]")
axs[0, 0].grid(True)

axs[0, 1].plot(freqs, X_fft, "b-", linewidth=1.2)
axs[0, 1].set_title("2. Widmo: Sygnał oryginalny")
axs[0, 1].set_xlabel("Częstotliwość [Hz]")
axs[0, 1].set_xlim(0, Fs / 2)
axs[0, 1].grid(True)

axs[1, 0].plot(t1, x_res1, "r-", linewidth=1.2)
axs[1, 0].set_title(
    f"3. Sygnał po resamplingu 750 Hz BEZ FILTRÓW (Fs1 = {int(Fs1)} Hz)"
)
axs[1, 0].set_xlabel("Czas [s]")
axs[1, 0].grid(True)

axs[1, 1].plot(freqs1, X_res1_fft, "r-", linewidth=1.2)
axs[1, 1].set_title("4. Widmo: Resampling bez filtrów (Aliasing)")
axs[1, 1].set_xlabel("Częstotliwość [Hz]")
axs[1, 1].set_xlim(0, Fs1 / 2)
axs[1, 1].grid(True)

plt.tight_layout()
plt.show()
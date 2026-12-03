import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

Fs = 360.0
duration = 3.0
t = np.arange(0, duration, 1.0 / Fs)
N_samples = len(t)

np.random.seed(42)
x = np.zeros_like(t)
for bt in np.arange(0.2, duration, 0.8) + np.random.normal(0, 0.01, 4):
    x += (
        0.12 * np.exp(-((t - bt - 0.12) ** 2) / 0.00045)
        - 0.05 * np.exp(-((t - bt - 0.20) ** 2) / 0.000018)
        + 1.60 * np.exp(-((t - bt - 0.23) ** 2) / 0.00005)
        - 0.30 * np.exp(-((t - bt - 0.26) ** 2) / 0.000072)
        + 0.35 * np.exp(-((t - bt - 0.42) ** 2) / 0.0018)
        + 0.04 * np.exp(-((t - bt - 0.58) ** 2) / 0.00125)
    )

f_noise = 50.0
x_noisy = x + 0.15 * np.sin(2 * np.pi * f_noise * t) + np.random.normal(0, 0.02, N_samples)

b, a = signal.iirnotch(f_noise, 30.0, Fs)
y_filtered = signal.lfilter(b, a, x_noisy)

freqs = np.fft.rfftfreq(N_samples, d=1.0 / Fs)
X_fft = np.abs(np.fft.rfft(x_noisy)) / N_samples * 2
Y_fft = np.abs(np.fft.rfft(y_filtered)) / N_samples * 2

freq_mask = freqs <= 100.0

fig, axes = plt.subplots(5, 1, figsize=(12, 16))

axes[0].plot(t, x_noisy, 'b-')
axes[0].set_title('Zaszumiony sygnał EKG')
axes[0].grid(True)

axes[1].plot(t, y_filtered, 'g-')
axes[1].set_title('Sygnał EKG po filtracji (iirnotch + lfilter)')
axes[1].grid(True)

axes[2].plot(freqs[freq_mask], X_fft[freq_mask], 'r-')
axes[2].set_title('Widmo przed filtracją')
axes[2].grid(True)

axes[3].plot(freqs[freq_mask], Y_fft[freq_mask], 'm-')
axes[3].set_title('Widmo po filtracji')
axes[3].grid(True)

# 5. Wykres: Analiza przesunięcia fazowego + składowa 50 Hz (zoom na QRS)
zoom_mask = (t >= 0.35) & (t <= 0.55)
axes[4].plot(t[zoom_mask], x[zoom_mask], 'b-', label='Czysty sygnał (referencja)', alpha=0.8, linewidth=2.0)
axes[4].plot(t[zoom_mask], y_filtered[zoom_mask], 'g-', label='Po lfilter (przesunięty)', alpha=0.8, linewidth=1.5)

# Dodanie małej, widocznej sinusoidy 50 Hz
sine_50hz = 0.08 * np.sin(2 * np.pi * f_noise * t[zoom_mask])
axes[4].plot(t[zoom_mask], sine_50hz, 'y--', label='Sinusoida 50 Hz (zakłócenie)', alpha=0.9, linewidth=1.5)

axes[4].set_title('Analiza przesunięcia fazowego + składowa 50 Hz (zoom na QRS)')
axes[4].legend(fontsize=9)
axes[4].grid(True)

plt.tight_layout()
plt.show()
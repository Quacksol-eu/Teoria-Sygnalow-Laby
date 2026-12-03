import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

Fs = 360.0
desired_samples = 1000
t = np.arange(desired_samples) / Fs
N_samples = len(t)

np.random.seed(42)
x = np.zeros_like(t)
for bt in np.arange(0.2, 3.0, 0.8) + np.random.normal(0, 0.01, 4):
    if bt < desired_samples / Fs:
        x += (
            0.12 * np.exp(-((t - bt - 0.12) ** 2) / 0.00045)
            - 0.05 * np.exp(-((t - bt - 0.20) ** 2) / 0.000018)
            + 1.60 * np.exp(-((t - bt - 0.23) ** 2) / 0.00005)
            - 0.30 * np.exp(-((t - bt - 0.26) ** 2) / 0.000072)
            + 0.35 * np.exp(-((t - bt - 0.42) ** 2) / 0.0018)
            + 0.04 * np.exp(-((t - bt - 0.58) ** 2) / 0.00125)
        )

# Dodanie szumu Gaussa o zerowej średniej i odchyleniu standardowym 0.1
noise_std = 0.1
x_noisy = x + np.random.normal(0, noise_std, N_samples)

# Filtr dolnoprzepustowy (np. Butterworth 4. rzędu, częstotliwość odcięcia 40 Hz)
nyq = 0.5 * Fs
cutoff = 40.0
b, a = signal.butter(4, cutoff / nyq, btype='low')
y_filtered = signal.lfilter(b, a, x_noisy)

freqs = np.fft.rfftfreq(N_samples, d=1.0 / Fs)
freq_mask = freqs <= 100.0

X_clean_fft = np.abs(np.fft.rfft(x)) / N_samples * 2
X_noisy_fft = np.abs(np.fft.rfft(x_noisy)) / N_samples * 2
Y_filtered_fft = np.abs(np.fft.rfft(y_filtered)) / N_samples * 2

fig, axes = plt.subplots(3, 2, figsize=(14, 10))

axes[0, 0].plot(t, x, 'b-')
axes[0, 0].set_title('Czyste EKG')
axes[0, 0].grid(True)
axes[0, 1].plot(freqs[freq_mask], X_clean_fft[freq_mask], 'b-')
axes[0, 1].set_title('Widmo: Czyste EKG')
axes[0, 1].grid(True)

axes[1, 0].plot(t, x_noisy, 'r-')
axes[1, 0].set_title('Zaszumione EKG (Szum Gaussa)')
axes[1, 0].grid(True)
axes[1, 1].plot(freqs[freq_mask], X_noisy_fft[freq_mask], 'r-')
axes[1, 1].set_title('Widmo: Zaszumione EKG')
axes[1, 1].grid(True)

axes[2, 0].plot(t, y_filtered, 'g-')
axes[2, 0].set_title('EKG po filtracji dolnoprzepustowej')
axes[2, 0].grid(True)
axes[2, 1].plot(freqs[freq_mask], Y_filtered_fft[freq_mask], 'g-')
axes[2, 1].set_title('Widmo: Po filtracji dolnoprzepustowej')
axes[2, 1].grid(True)

plt.tight_layout()
plt.show()
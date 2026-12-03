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

noise_std = 0.1
x_noisy = x + np.random.normal(0, noise_std, N_samples)

nyq = 0.5 * Fs
cutoff = 40.0

# Filtr IIR (Bessel) + lfilter
b_iir, a_iir = signal.bessel(4, cutoff / nyq, btype='low')
y_iir = signal.lfilter(b_iir, a_iir, x_noisy)

# Filtr FIR (Hamming) + lfilter
numtaps = 51
b_fir = signal.firwin(numtaps, cutoff / nyq, window='hamming')
y_fir = signal.lfilter(b_fir, [1.0], x_noisy)

freqs = np.fft.rfftfreq(N_samples, d=1.0 / Fs)
freq_mask = freqs <= 100.0

X_clean_fft = np.abs(np.fft.rfft(x)) / N_samples * 2
X_noisy_fft = np.abs(np.fft.rfft(x_noisy)) / N_samples * 2
Y_iir_fft = np.abs(np.fft.rfft(y_iir)) / N_samples * 2
Y_fir_fft = np.abs(np.fft.rfft(y_fir)) / N_samples * 2

# Tworzenie siatki za pomocą GridSpec (5 wierszy, 2 kolumny)
fig = plt.figure(figsize=(14, 22))
gs = fig.add_gridspec(5, 2)

# 1. Czyste EKG
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(t, x, 'b-')
ax1.set_title('1. Czyste EKG')
ax1.grid(True)

# 2. Widmo: Czyste EKG
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(freqs[freq_mask], X_clean_fft[freq_mask], 'b-')
ax2.set_title('2. Widmo: Czyste EKG')
ax2.grid(True)

# 3. Zaszumione EKG
ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(t, x_noisy, 'r-')
ax3.set_title('3. Zaszumione EKG (Szum Gaussa)')
ax3.grid(True)

# 4. Widmo: Zaszumione EKG
ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(freqs[freq_mask], X_noisy_fft[freq_mask], 'r-')
ax4.set_title('4. Widmo: Zaszumione EKG')
ax4.grid(True)

# 5. EKG po IIR
ax5 = fig.add_subplot(gs[2, 0])
ax5.plot(t, y_iir, 'g-')
ax5.set_title('5. EKG po filtrze IIR (Bessel + lfilter)')
ax5.grid(True)

# 6. Widmo: IIR
ax6 = fig.add_subplot(gs[2, 1])
ax6.plot(freqs[freq_mask], Y_iir_fft[freq_mask], 'g-')
ax6.set_title('6. Widmo: IIR')
ax6.grid(True)

# 7. EKG po FIR
ax7 = fig.add_subplot(gs[3, 0])
ax7.plot(t, y_fir, 'c-')
ax7.set_title('7. EKG po filtrze FIR (Hamming + lfilter)')
ax7.grid(True)

# 8. Widmo: FIR
ax8 = fig.add_subplot(gs[3, 1])
ax8.plot(freqs[freq_mask], Y_fir_fft[freq_mask], 'c-')
ax8.set_title('8. Widmo: FIR')
ax8.grid(True)

# 9. Duży wykres porównawczy – jeden okres + czysta sinusoida 50 Hz
ax_compare = fig.add_subplot(gs[4, :])
ax_compare.plot(t, x, 'b-', label='Oryginał', alpha=0.8, linewidth=2.0)
ax_compare.plot(
    t, y_iir, 'g-', label='IIR lfilter (nieliniowa faza)', alpha=0.8, linewidth=1.5
)
ax_compare.plot(
    t,
    y_fir,
    'm-',
    label='FIR lfilter (stałe opóźnienie liniowe)',
    alpha=0.8,
    linewidth=1.5,
)

# Dodanie czystej sinusoidy 50 Hz o widocznej, małej amplitudzie (np. 0.08)
sine_50hz = 0.08 * np.sin(2 * np.pi * 50.0 * t)
ax_compare.plot(
    t,
    sine_50hz,
    'y--',
    label='Sinusoida 50 Hz (zakłócenie sieciowe)',
    alpha=0.9,
    linewidth=1.5,
)

ax_compare.set_title(
    '9. Analiza przesunięcia fazowego + składowa 50 Hz (Zoom na jeden okres)'
)
ax_compare.set_xlabel('Czas [s]')
ax_compare.set_ylabel('Amplituda')
ax_compare.set_xlim(0.35, 1.1)  # Skupienie widoku na jednym wybranym cyklu
ax_compare.legend(fontsize=9)
ax_compare.grid(True)

plt.tight_layout()
plt.show()
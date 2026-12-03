import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

Fs = 200.0
N_samples = int(1000)
T = 1.0
f0 = 1.0 / T

t = np.arange(N_samples) / Fs

x = signal.square(2 * np.pi * f0 * t)

f_harmonic = 3.0 * f0  
lowcut, highcut = 2.5, 3.5
nyq = 0.5 * Fs

b, a = signal.ellip(4, 1, 40, [lowcut / nyq, highcut / nyq], btype='bandpass')

y_filtered = signal.lfilter(b, a, x)


freqs = np.fft.rfftfreq(N_samples, d=1.0/Fs)
X_fft = np.abs(np.fft.rfft(x)) / N_samples * 2
Y_fft = np.abs(np.fft.rfft(y_filtered)) / N_samples * 2

time_window = 3.0 * T          
time_mask = t <= time_window

max_freq = 15.0 * f0        
freq_mask = freqs <= max_freq

fig, axes = plt.subplots(4, 1, figsize=(12, 14))
axes = axes.flatten()

axes[0].plot(t[time_mask], x[time_mask], 'b-')
axes[0].set_title('Sygnał prostokątny przed filtracją')
axes[0].grid(True, linestyle=':', alpha=0.7)

axes[1].plot(t[time_mask], y_filtered[time_mask], 'r-')
axes[1].set_title('Sygnał po filtracji (wyizolowana 3. harmoniczna)')
axes[1].grid(True, linestyle=':', alpha=0.7)

axes[2].stem(freqs[freq_mask], X_fft[freq_mask], linefmt='g-', markerfmt='go', basefmt=' ')
axes[2].set_title('Widmo amplitudowe przed filtracją')
axes[2].grid(True, linestyle=':', alpha=0.7)

axes[3].stem(freqs[freq_mask], Y_fft[freq_mask], linefmt='m-', markerfmt='mo', basefmt=' ')
axes[3].set_title('Widmo amplitudowe po filtracji')
axes[3].grid(True, linestyle=':', alpha=0.7)

plt.tight_layout()
plt.show()
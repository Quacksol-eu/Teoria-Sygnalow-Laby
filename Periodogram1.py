function [I_k, freq] = periodogram_lab(x, w)
    L = length(w);
    x_w = x(1:L) .* reshape(w, size(x(1:L)));
    U = sum(w.^2) / L;
    X = fft(x_w);
    I_k = (1 / (L * U)) * abs(X).^2;
    freq = (0:L-1)' * (2 * pi / L);
end
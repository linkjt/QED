import numpy as np
import sounddevice as sd
from main import get_mic_bits

print(sd.query_devices())  # Verify your USB mic index

bits = get_mic_bits(200_000, samplerate=48000, lsb_count=1)
p1 = float(np.mean(bits))
p0 = 1.0 - p1
p_max = max(p0, p1)
h_min_est = -np.log2(p_max) if p_max < 1.0 else 0.0

print(f"p(0)={p0:.4f}, p(1)={p1:.4f}, estimated H_min (IID upper bound)={h_min_est:.4f} bits/bit")
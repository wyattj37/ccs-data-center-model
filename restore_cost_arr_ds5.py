from pathlib import Path
import subprocess
import tempfile

import numpy as np

files = Path(__file__).resolve().parent / "Files"
with tempfile.TemporaryDirectory() as temp:
    encoded_file = Path(temp) / "cost_arr_ds5_q8.npy"
    subprocess.run(
        ["zstd", "-dq", str(files / "cost_arr_ds5_q8.npy.zst"), "-o", str(encoded_file)],
        check=True,
    )
    encoded = np.load(encoded_file, mmap_mode="r")
    restored = np.lib.format.open_memmap(
        files / "cost_arr_ds5.npy", mode="w+", dtype=np.float16, shape=encoded.shape
    )
    for row in range(0, encoded.shape[0], 256):
        restored[row : row + 256] = 1 + encoded[row : row + 256].astype(np.float32) * (29 / 255)
    restored.flush()

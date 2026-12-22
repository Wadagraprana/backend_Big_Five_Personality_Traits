# ML Models Folder

Folder ini untuk menyimpan trained machine learning models.

## Big Five Personality Model

| File | Isi |
|---|---|
| `bigfive_stage01_synthetic.pth` | **Smoke model** (default saat ini). Bundle format §2.10 (bobot + config + metadata), dibangun offline dari `checkpoints/synthetic/stage_01_best.pt` run smoke Kaggle: Stage 1, 4 kelas Q1–Q4, 3 epoch, 50 clip, **label acak** (test acc 0.14). Hanya untuk tes wiring. |
| `bigfive_parity.pt` | Satu clip test (`1Lv72Si4GnY.000.mp4`) + `expected_probs` untuk `tests/test_bigfive_parity.py` |

Target final: `bigfive_stage07.pth` (Stage 7, 3 kelas, label asli). Untuk menghasilkannya, jalankan notebook dengan `DATA_SOURCE="kaggle"`, `ALLOW_SYNTHETIC_LABELS=False`, `DATA_PROFILE="full"`, `MODEL_PROFILE="stages_6_10"`, lalu export cell.

- Kedua file di-track dengan **Git LFS** (`.gitattributes`). Setelah clone, jalankan `git lfs pull`.
- Path model bisa diganti dengan env `PERSONALITY_MODEL_PATH`.
- Cek isi bundle tanpa menjalankan server:

```python
import torch
b = torch.load("ml_models/bigfive_stage01_synthetic.pth", map_location="cpu", weights_only=True)
print({k: v for k, v in b.items() if k != "state_dict"})
```

### Mengganti model

1. Kaggle → notebook → tab **Output** → `export/` → download `bigfive_stageXX_<tag>.pth` dan `bigfive_stageXX_<tag>_parity.pt`.
2. Simpan sebagai `ml_models/bigfive_stage07.pth` dan `ml_models/bigfive_parity.pt` (timpa yang lama), lalu ubah default `PERSONALITY_MODEL_PATH` di `config.py` atau set env-nya. Hapus smoke model.
3. Pastikan `synthetic_labels` bernilai `False`.
4. Jalankan `pytest tests/test_bigfive_parity.py`.

## Format yang Didukung

- `.pkl` - Pickle (scikit-learn, general Python objects)
- `.joblib` - Joblib (lebih efisien untuk scikit-learn)
- `.h5` - Keras/TensorFlow models
- `.pt` / `.pth` - PyTorch models
- `.onnx` - ONNX format (cross-platform)

## Notes

- **JANGAN commit** model yang terlalu besar ke Git tanpa LFS
- Gunakan Git LFS untuk model >100MB
- Atau simpan model di cloud storage (S3, GCS, Azure Blob)

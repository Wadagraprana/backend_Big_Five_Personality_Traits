"""
Big Five Package
================
Model dan preprocessing untuk prediksi Big Five personality dari video wajah

Berisi:
- model.py      : arsitektur PersonalityModel (Swin + emotion + Ada-DF) dan load_bundle()
- preprocess.py : video -> 5 wajah terbaik + emotion (+ ArcFace)

Kode disalin dari notebook big_five_face_pipeline.ipynb (Part 1 & Part 2),
sehingga input dan bobot sama persis dengan saat training.
"""

# FLAME Model Files

Register and accept the applicable license terms on the [FLAME website](https://flame.is.tue.mpg.de/).

1. **`generic_model.pkl`** — FLAME 2020 generic model
   - Download "FLAME 2020" and extract `generic_model.pkl`

2. **`FLAME_albedo_from_BFM.npz`** — BFM-based texture model
   - Use the file from the [camenduru/BFM Hugging Face mirror](https://huggingface.co/camenduru/BFM/blob/main/FLAME_albedo_from_BFM.npz), as selected for this setup. This is a third-party mirror; follow the FLAME texture license. The official FLAME texture-space archive is a separate download and has not been verified to contain this file.

3. **`landmark_embedding.npy`** — FLAME landmark embedding
   - Download [DECA's landmark embedding](https://github.com/yfeng95/DECA/blob/master/data/landmark_embedding.npy). It matches the file in the inspected EMOCA FLAME archive byte for byte, and its keys and types match this project's loader. The separate FLAME **MediaPipe Landmark Embedding** download uses a different format and cannot be used directly.

4. **`FLAME_masks.pkl`** — Vertex masks for different face regions
   - Download [FLAME Vertex Masks](https://files.is.tue.mpg.de/tbolkart/FLAME/FLAME_masks.zip).

Place all four files in this directory (`pretrained_models/flame/`).

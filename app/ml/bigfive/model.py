"""
Big Five Model
==============
Arsitektur PersonalityModel (notebook cell c032) dan loader untuk bundle .pth

Nama atribut (backbone, emotion, arc, temporal, pool, drop, aux, tar) harus sama
dengan notebook, karena key state_dict bergantung padanya (load strict=True).
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import timm

BUNDLE_FORMAT = 1


class FrameAttention(nn.Module):
    """Stage 2+: per-frame softmax weights menggantikan mean pooling"""

    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, max(d // 4, 8)), nn.Tanh(), nn.Linear(max(d // 4, 8), 1))

    def forward(self, x):                       # x: [B, F, d]
        w = torch.softmax(self.score(x).squeeze(-1), dim=1)    # [B, F]
        return (x * w.unsqueeze(-1)).sum(1), w


class TemporalEncoder(nn.Module):
    """Stage 4+: Transformer encoder atas urutan 5 frame (learned positional embedding)"""

    def __init__(self, d, heads, layers, n_frames):
        super().__init__()
        assert d % heads == 0, f"d={d} harus habis dibagi heads={heads}"
        self.pos = nn.Parameter(torch.zeros(1, n_frames, d))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)

    def forward(self, x):
        return self.encoder(x + self.pos)


class AdaDFBranch(nn.Module):
    """Satu branch Ada-DF: attention (FC+sigmoid) dan FC classifier per trait Big Five"""

    def __init__(self, d, n_traits, n_classes):
        super().__init__()
        self.att = nn.ModuleList([nn.Sequential(nn.Linear(d, 1), nn.Sigmoid()) for _ in range(n_traits)])
        self.cls = nn.ModuleList([nn.Linear(d, n_classes) for _ in range(n_traits)])

    def forward(self, x):                       # x: [B, d]
        logits, atts = [], []
        for att, cls in zip(self.att, self.cls):
            a = att(x)                          # [B, 1]
            logits.append(cls(x * a))
            atts.append(a)
        return torch.stack(logits, 1), torch.cat(atts, 1)       # [B,T,C], [B,T]


class PersonalityModel(nn.Module):
    """
    Swin (visual) || emotion branch (|| ArcFace) per frame -> (temporal) -> pooling -> Ada-DF

    Global notebook (SWIN_NAME, N_FRAMES, TEMPORAL_*, TRAITS) dijadikan argumen.
    Backbone dibuat dengan pretrained=False karena bobot Swin ada di bundle.
    Branch `aux` hanya dipakai saat training, tapi tetap ada agar strict=True berlaku.
    """

    def __init__(self, cfg, drop_rate, swin_name="swin_tiny_patch4_window7_224", n_frames=5, n_traits=5,
                 temporal_heads=4, temporal_layers=1):
        super().__init__()
        self.cfg = cfg
        self.backbone = timm.create_model(swin_name, pretrained=False, num_classes=0)
        d = self.backbone.num_features
        self.emotion = nn.Sequential(nn.Linear(7, 128), nn.ReLU(), nn.BatchNorm1d(128))
        d += 128
        if cfg["arcface"]:
            self.arc = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.BatchNorm1d(128))
            d += 128
        self.temporal = TemporalEncoder(d, temporal_heads, temporal_layers, n_frames) if cfg["temporal"] else None
        self.pool = FrameAttention(d) if cfg["agg"] == "attn" else None
        self.drop = nn.Dropout(drop_rate)
        self.aux = AdaDFBranch(d, n_traits, cfg["n_classes"])
        self.tar = AdaDFBranch(d, n_traits, cfg["n_classes"])
        self.feat_dim = d

    def forward(self, images, emotion, arcface):
        B, Fr = images.shape[:2]
        parts = [self.backbone(images.flatten(0, 1)), self.emotion(emotion.flatten(0, 1))]
        if self.cfg["arcface"]:
            parts.append(self.arc(arcface.flatten(0, 1)))
        x = torch.cat(parts, -1).view(B, Fr, -1)                 # [B, 5, d]
        if self.temporal is not None:
            x = self.temporal(x)
        if self.pool is not None:
            video, frame_w = self.pool(x)
        else:
            video, frame_w = x.mean(1), None
        video = self.drop(video)
        aux_logits, aux_att = self.aux(video)
        tar_logits, tar_att = self.tar(video)
        return dict(aux_logits=aux_logits, tar_logits=tar_logits, aux_att=aux_att, tar_att=tar_att, frame_w=frame_w)


def build_model(bundle: Dict[str, Any]) -> PersonalityModel:
    """Bangun PersonalityModel dari bundle dan load bobotnya (strict=True, fp32, eval mode)"""
    model = PersonalityModel(
        bundle["config"], bundle["hparams"]["drop_rate"],
        swin_name=bundle["swin_name"], n_frames=bundle["n_frames"], n_traits=len(bundle["traits"]),
        temporal_heads=bundle["temporal_heads"], temporal_layers=bundle["temporal_layers"],
    )
    state = {k: v.float() if v.is_floating_point() else v for k, v in bundle["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_bundle(path, device="cpu") -> Tuple[PersonalityModel, Dict[str, Any]]:
    """
    Load bundle .pth hasil export notebook (§2.10)

    Returns:
        (model di `device`, metadata bundle tanpa state_dict)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file tidak ditemukan: {path}")
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("format_version") != BUNDLE_FORMAT:
        raise ValueError(f"format_version {bundle.get('format_version')} tidak didukung (harus {BUNDLE_FORMAT})")
    model = build_model(bundle).to(device)
    meta = {k: v for k, v in bundle.items() if k != "state_dict"}
    return model, meta

"""Speech Commands v0.02 keyword spotting under background-noise shift (protocol amendment 1.5).

Data: Warden (2018), CC BY 4.0, official validation/testing lists. Waveforms are read with scipy (16-bit PCM,
16 kHz), padded to 1 s and cached as int16 arrays under CACHE/speech. Features are 40-band log-mel
spectrograms computed on the GPU. The noisy target sets mix the dataset's own background-noise recordings at a
fixed SNR; adaptation/validation clips draw noise from the first half of each recording, test clips from the
second half, with offsets fixed per noise type.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cifar_common import CACHE

SPEECH = CACHE / "speech"
RAW = SPEECH / "raw"
ARCHIVE_SHA256 = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"
NOISES = ["white_noise", "pink_noise", "running_tap", "exercise_bike", "doing_the_dishes"]
SNR_DB = 0.0
SR, LEN, N_MELS, N_FFT, WIN, HOP = 16000, 16000, 40, 512, 400, 160
SHIFT = 10


def words():
    return sorted(d.name for d in RAW.iterdir() if d.is_dir() and not d.name.startswith("_"))


def speaker(rel: str) -> str:
    return rel.split("/")[-1].split("_nohash_")[0]


def bucket(spk: str, mod: int) -> int:
    return zlib.crc32(spk.encode()) % mod


def _read(rel):
    from scipy.io import wavfile
    sr, w = wavfile.read(RAW / rel)
    assert sr == SR and w.dtype == np.int16, rel
    out = np.zeros(LEN, np.int16)
    out[:min(len(w), LEN)] = w[:LEN]
    return out, min(len(w), LEN)


def prepare():
    """Read all clips once and cache int16 waveforms, lengths, labels and speakers per split."""
    if (SPEECH / "manifest.json").exists():
        return json.loads((SPEECH / "manifest.json").read_text())
    ws = words()
    val = set((RAW / "validation_list.txt").read_text().split())
    test = set((RAW / "testing_list.txt").read_text().split())
    allf = sorted(f"{w}/{p.name}" for w in ws for p in (RAW / w).glob("*.wav"))
    splits = {"train": [f for f in allf if f not in val and f not in test],
              "val": sorted(f for f in allf if f in val), "test": sorted(f for f in allf if f in test)}
    man = {"words": ws, "counts": {}}
    for s, files in splits.items():
        wav = np.zeros((len(files), LEN), np.int16)
        lens = np.zeros(len(files), np.int32)
        for i, f in enumerate(files):
            wav[i], lens[i] = _read(f)
        np.save(SPEECH / f"wav_{s}.npy", wav)
        np.save(SPEECH / f"len_{s}.npy", lens)
        np.save(SPEECH / f"y_{s}.npy", np.array([ws.index(f.split("/")[0]) for f in files], np.int64))
        (SPEECH / f"files_{s}.txt").write_text("\n".join(files))
        man["counts"][s] = {"clips": len(files), "speakers": len({speaker(f) for f in files})}
    man["files_sha256"] = {s: hashlib.sha256((SPEECH / f"files_{s}.txt").read_bytes()).hexdigest() for s in splits}
    (SPEECH / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


def load_split(s):
    files = (SPEECH / f"files_{s}.txt").read_text().split("\n")
    return (np.load(SPEECH / f"wav_{s}.npy", mmap_mode="r"), np.load(SPEECH / f"len_{s}.npy"),
            np.load(SPEECH / f"y_{s}.npy"), np.array([speaker(f) for f in files]))


def mel_fb(device):
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)
    mels = np.linspace(hz2mel(20.0), hz2mel(SR / 2), N_MELS + 2)
    hz = 700 * (10 ** (mels / 2595) - 1)
    bins = np.fft.rfftfreq(N_FFT, 1 / SR)
    fb = np.zeros((N_MELS, len(bins)))
    for i in range(N_MELS):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)), 0, None)
    return torch.tensor(fb, dtype=torch.float32, device=device)


@torch.no_grad()
def logmel(wav: torch.Tensor, device="cuda", bs=2000) -> torch.Tensor:
    """wav: (N, LEN) float in [-1, 1] or int16 -> (N, 1, 40, 101) float32 log-mel."""
    fb, win, out = mel_fb(device), torch.hann_window(WIN, device=device), []
    for i in range(0, len(wav), bs):
        x = wav[i:i + bs].to(device, torch.float32)
        if wav.dtype == torch.int16:
            x = x / 32768
        S = torch.stft(x, N_FFT, HOP, WIN, win, center=True, return_complex=True).abs() ** 2
        out.append(torch.log(torch.einsum("mf,nft->nmt", fb, S) + 1e-6).unsqueeze(1))
    return torch.cat(out)


def feature_stats(device="cuda"):
    p = SPEECH / "feature_stats.npz"
    if p.exists():
        z = np.load(p)
        return torch.tensor(z["mean"], device=device), torch.tensor(z["std"], device=device)
    wav, _, _, spk = load_split("train")
    src = np.array([bucket(s, 20) != 0 for s in spk])
    f = logmel(torch.from_numpy(np.ascontiguousarray(np.asarray(wav)[src][::4])), device)
    mean, std = f.mean(dim=(0, 3), keepdim=True)[0], f.std(dim=(0, 3), keepdim=True)[0]
    np.savez(p, mean=mean.cpu().numpy(), std=std.cpu().numpy())
    return mean, std


def features(wav_float: torch.Tensor, device="cuda") -> torch.Tensor:
    mean, std = feature_stats(device)
    return ((logmel(wav_float, device) - mean) / std).to(torch.float16)


def noise_wave(name):
    from scipy.io import wavfile
    sr, w = wavfile.read(RAW / "_background_noise_" / f"{name}.wav")
    assert sr == SR
    w = w.astype(np.float32)
    return w / 32768 if np.abs(w).max() > 1.5 else w


def mix(wav_i16, lens, noise, first_half: bool, seed: int, snr_db=SNR_DB):
    """Additive noise at a fixed SNR; signal power over each clip's own samples."""
    half = len(noise) // 2
    seg = noise[:half] if first_half else noise[half:]
    g = np.random.default_rng(seed)
    offs = g.integers(0, len(seg) - LEN, len(wav_i16))
    s = np.asarray(wav_i16, dtype=np.float32) / 32768
    n = np.stack([seg[o:o + LEN] for o in offs])
    ps = np.array([np.mean(s[i, :max(l, 1)] ** 2) for i, l in enumerate(lens)])
    pn = np.mean(n ** 2, axis=1) + 1e-12
    scale = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return torch.tensor(s + scale[:, None] * n)


def target_sets(noise_name, device="cuda"):
    """Noisy adaptation pool, target validation and test sets (features on device, float16)."""
    k = NOISES.index(noise_name)
    noise = noise_wave(noise_name)
    wv, lv, yv, sv = load_split("val")
    wt, lt, yt, _ = load_split("test")
    is_tval = np.array([bucket(s, 5) == 0 for s in sv])
    xv = features(mix(wv, lv, noise, True, 1000 + k), device)
    xt = features(mix(wt, lt, noise, False, 2000 + k), device)
    yv, yt = torch.tensor(yv, device=device), torch.tensor(yt, device=device)
    pool, tval = np.where(~is_tval)[0], np.where(is_tval)[0]
    return dict(xpool=xv[pool], ypool=yv[pool], xva=xv[tval], yva=yv[tval], xte=xt, yte=yt)


def norm(x):
    return x.float()


def shift(x):
    """Random time shift of up to SHIFT frames (zero = band mean after standardisation)."""
    n, T = x.shape[0], x.shape[-1]
    xp = F.pad(x.float(), (SHIFT, SHIFT))
    j = torch.randint(0, 2 * SHIFT + 1, (n,), device=x.device)
    idx = (j[:, None] + torch.arange(T, device=x.device)[None]).view(n, 1, 1, T).expand(n, 1, x.shape[2], T)
    return xp.gather(3, idx)


@torch.no_grad()
def accuracy(model, x, y, bs=1000):
    model.eval()
    correct = 0
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(norm(x[i:i + bs]))
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(x)


class SpeechCNN(nn.Module):
    """Stem conv (1->64) + three pairs of 3x3 convs (64, 128, 256) with BN/ReLU and 2x2 max-pool, GAP, fc."""

    def __init__(self, n_classes=35, widths=(64, 128, 256)):
        super().__init__()
        self.conv1 = nn.Conv2d(1, widths[0], 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(widths[0])
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            for j in range(2):
                layers += [nn.Conv2d(cin, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)]
                cin = w
            layers.append(nn.MaxPool2d(2))
        self.body = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, n_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.body(x)
        return self.fc(x.mean(dim=(2, 3)))

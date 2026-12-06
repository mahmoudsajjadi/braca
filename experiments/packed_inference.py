"""Benchmark verified ResNet-50 factor payloads on CUDA TinyGEMM."""
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50

from heldout_precision import CACHE, decode_factors, sha256, unpack
from braca.adapters import replace_modules
from braca.qbraca import base_unit_bytes

ROOT = Path(__file__).resolve().parents[1]
DTYPE = torch.bfloat16
GROUP = 32
TILES = 8
WARMUP = 10
REPEATS = 30
SEED = 20261205


def gpu(array):
    return torch.as_tensor(array, device="cuda", dtype=DTYPE).contiguous()


def native_weight(codes):
    rows, cols = codes.shape
    # Zero is represented by code 8. CUDA requires whole output and input tiles.
    rows_pad = (rows + 15) // 16 * 16
    cols_pad = (cols + 127) // 128 * 128
    unsigned = torch.full((rows_pad, cols_pad), 8, dtype=torch.uint8, device="cuda")
    unsigned[:rows, :cols] = torch.as_tensor(codes + 8, dtype=torch.uint8, device="cuda")
    pair = (unsigned[:, ::2] << 4) | unsigned[:, 1::2]
    packed = torch.ops.aten._convert_weight_to_int4pack(pair.contiguous(), TILES)
    params = torch.zeros((cols_pad // GROUP, rows_pad, 2), dtype=DTYPE, device="cuda")
    params[..., 0] = 1
    return packed, params, cols_pad - cols


class FactorConv(nn.Module):
    def __init__(self, conv, payload, rank, packed):
        super().__init__()
        self.weight_shape = tuple(conv.weight.shape)
        self.stride, self.padding, self.dilation = conv.stride, conv.padding, conv.dilation
        self.rank, self.packed = rank, packed
        m, c, kh, kw = self.weight_shape
        n = c * kh * kw
        assert conv.groups == 1 and conv.bias is None and rank > 0
        if not packed:
            left, right = decode_factors(payload, m, n, rank)
            self.register_buffer("left", gpu(left.T.reshape(m, rank, 1, 1).copy()))
            self.register_buffer("right", gpu(right.reshape(rank, c, kh, kw)))
            return
        units = payload.reshape(rank, base_unit_bytes(m, n, 4))
        codes = np.stack([unpack(unit[:-8], 4, m + n) for unit in units])
        scales = units[:, -8:].copy().view("<f4")
        self.register_buffer("scale", gpu(scales[:, 0] * scales[:, 1]))
        left, lp, self.left_pad = native_weight(codes[:, :m].T)
        right, rp, self.right_pad = native_weight(codes[:, m:])
        for name, tensor in (("left", left), ("right", right), ("lp", lp), ("rp", rp)):
            self.register_buffer(name, tensor)

    def forward(self, x):
        if not self.packed:
            z = F.conv2d(x, self.right, stride=self.stride,
                         padding=self.padding, dilation=self.dilation)
            return F.conv2d(z, self.left)
        m, _, kh, kw = self.weight_shape
        b, _, h, w = x.shape
        oh = (h + 2 * self.padding[0] - self.dilation[0] * (kh - 1) - 1) // self.stride[0] + 1
        ow = (w + 2 * self.padding[1] - self.dilation[1] * (kw - 1) - 1) // self.stride[1] + 1
        if (kh, kw) == (1, 1) and self.padding == (0, 0):
            patches = x[:, :, ::self.stride[0], ::self.stride[1]].permute(0, 2, 3, 1).reshape(b * oh * ow, -1)
        else:
            patches = F.unfold(x, (kh, kw), self.dilation, self.padding, self.stride)
            patches = patches.transpose(1, 2).reshape(b * oh * ow, -1)
        z = torch.ops.aten._weight_int4pack_mm(F.pad(patches, (0, self.right_pad)).contiguous(),
                                               self.right, GROUP, self.rp)
        z = z[:, :self.rank] * self.scale
        y = torch.ops.aten._weight_int4pack_mm(F.pad(z, (0, self.left_pad)).contiguous(),
                                               self.left, GROUP, self.lp)
        return y[:, :m].reshape(b, oh, ow, m).permute(0, 3, 1, 2).contiguous()


def load(bundle, layout, packed):
    model = resnet50(weights=None).eval()
    fixed = {key: torch.from_numpy(bundle[key]) for key in bundle.files if key not in layout and key != "layout"}
    missing = model.load_state_dict(fixed, strict=False)
    assert set(missing.missing_keys) == set(layout) and not missing.unexpected_keys
    # Replace on the CPU first so the original dense tensors never occupy GPU memory.
    builders = {key.removesuffix(".weight"): (
        lambda layer, key=key: FactorConv(layer, bundle[key], layout[key]["rank"], packed))
        for key in layout}
    return replace_modules(model, builders).to(device="cuda")


@torch.inference_mode()
def benchmark(model, x):
    for _ in range(WARMUP):
        model(x)
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    wall_times = []
    for _ in range(REPEATS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start = time.perf_counter()
        a.record()
        output = model(x)
        b.record()
        b.synchronize()
        wall_times.append((time.perf_counter() - start) * 1000)
        times.append(a.elapsed_time(b))
        del output
    return {"resident_allocated_bytes": resident, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_ms_median": statistics.median(times), "cuda_ms_p95": float(np.percentile(times, 95)),
            "wall_ms_median": statistics.median(wall_times), "cuda_ms_samples": times,
            "wall_ms_samples": wall_times}


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    path = CACHE / "checkpoints" / "resnet50_conv_4bit_10pct.npz"
    prior = json.loads((ROOT / "results/theory_checks/heldout_precision.json").read_text())
    assert sha256(path) == prior["serialization"]["sha256"]
    samples = torch.randn((8, 3, 224, 224), dtype=torch.float32).cuda().to(DTYPE)
    results, reference = {}, {}
    with np.load(path, allow_pickle=False) as bundle:
        layout = json.loads(bundle["layout"].tobytes())
        for packed, method in ((False, "bf16_decoded_convolutions"), (True, "cuda_packed_int4")):
            model = load(bundle, layout, packed)
            for module in model.modules():
                if not isinstance(module, FactorConv):
                    module._apply(lambda tensor: tensor.to(DTYPE) if tensor.is_floating_point() else tensor,
                                  recurse=False)
            sizes = {"1": samples[:1], "8": samples}
            for size, x in sizes.items():
                metrics = benchmark(model, x)
                output = model(x).float().cpu()
                assert torch.isfinite(output).all()
                if not packed:
                    reference[size] = output
                else:
                    diff = (output - reference[size]).norm() / reference[size].norm()
                    metrics["relative_logit_l2_vs_decoded"] = float(diff)
                    metrics["top1_agreement_count"] = int((output.argmax(1) == reference[size].argmax(1)).sum())
                    assert diff < 0.05, (size, diff)
                results.setdefault(method, {})[size] = metrics
                print(method, size, {k: v for k, v in metrics.items() if not k.endswith("samples")}, flush=True)
            if packed:
                from torch.profiler import profile, ProfilerActivity
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    model(samples[:1])
                    torch.cuda.synchronize()
                events = [e.name for e in prof.events()]
                native_launches = [name for name in events if "tinygemm" in name.lower() and "int4" in name.lower()]
                assert events.count("aten::_weight_int4pack_mm") == 2 * len(layout)
                assert len(native_launches) == 2 * len(layout)
            del model
            torch.cuda.empty_cache()
    report = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "protocol": "1.21",
              "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
              "seed": SEED, "warmup": WARMUP, "repeats": REPEATS, "image_size": [224, 224],
              "gpu_allocator_scope": "PyTorch allocated device bytes, including model and inputs",
              "checkpoint_sha256": prior["checkpoint_sha256"], "bundle_sha256": sha256(path),
              "compressed_layers": len(layout), "packed_cuda_launches": len(native_launches),
              "native_kernel_names": sorted(set(native_launches)), "results": results}
    (ROOT / "results/theory_checks/packed_inference.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

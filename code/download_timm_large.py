"""Download 24 larger/modern 224x224 timm models (Swin, ViT-Base, ConvNeXt-Base, MLP-Mixer-B16,
MaxViT, CoAtNet, CAFormer, ResNet-101/152, etc.) into .runtime/models/timm/."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".runtime" / "models" / "timm"

MODELS = [
    "swin_tiny_patch4_window7_224.ms_in1k",
    "swinv2_cr_tiny_ns_224.sw_in1k",
    "resnet50.a1_in1k",
    "vit_small_patch16_224.augreg_in1k",
    "densenet169.tv_in1k",
    "densenet201.tv_in1k",
    "resnext50_32x4d.a1_in1k",
    "coatnet_0_rw_224.sw_in1k",
    "caformer_s18.sail_in1k",
    "convnextv2_tiny.fcmae_ft_in1k",
    "maxvit_tiny_tf_224.in1k",
    "resmlp_24_224.fb_distilled_in1k",
    "resnet101.a1_in1k",
    "swin_small_patch4_window7_224.ms_in1k",
    "convnext_small.fb_in1k",
    "convnext_small.fb_in22k_ft_in1k",
    "mixer_b16_224.goog_in21k_ft_in1k",
    "resnet152.a1_in1k",
    "wide_resnet50_2.racm_in1k",
    "swin_base_patch4_window7_224.ms_in1k",
    "vit_base_patch16_224.augreg2_in21k_ft_in1k",
    "deit_base_patch16_224.fb_in1k",
    "deit3_base_patch16_224.fb_in1k",
    "convnext_base.fb_in1k",
    "convnextv2_base.fcmae_ft_in1k",
    "swin_base_patch4_window7_224.ms_in22k_ft_in1k",
]


def dl(m: str):
    out = BASE / m / "model.safetensors"
    if out.exists() and out.stat().st_size > 1_000_000:
        return m, True
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    url = f"https://huggingface.co/timm/{m}/resolve/main/model.safetensors"
    r = subprocess.run(["curl", "-L", "-s", "-f", "-C", "-", "--connect-timeout", "20",
                        "--max-time", "1200", "--retry", "3", "-o", str(tmp), url])
    if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1_000_000:
        tmp.rename(out)
        return m, True
    return m, False


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as ex:
        for m, ok in ex.map(dl, MODELS):
            tag = "OK  " if ok else "FAIL"
            print(f"[timm-large] {tag} {m}", flush=True)

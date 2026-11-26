"""ResNet-50 model zoo (fixed architecture, varied training) following
Gavrikov & Keuper (CVPR 2024). Download + load utilities.

Usage:  python code/r50_zoo.py download      # fetch all reachable checkpoints
"""
import os
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZOO = ROOT / ".runtime" / "models" / "r50zoo"
TIMM_DIR = ROOT / ".runtime" / "models" / "timm"

HF = "https://huggingface.co"

# name in Gavrikov benchmark -> (kind, source)
TIMM_R50 = {
    "resnet50.a1_in1k": "resnet50.a1_in1k",
    "resnet50.a1h_in1k": "resnet50.a1h_in1k",
    "resnet50.a2_in1k": "resnet50.a2_in1k",
    "resnet50.a3_in1k": "resnet50.a3_in1k",
    "resnet50.b1k_in1k": "resnet50.b1k_in1k",
    "resnet50.c1_in1k": "resnet50.c1_in1k",
    "resnet50.d_in1k": "resnet50.d_in1k",
    "tv_resnet50": "resnet50.tv_in1k",
    "tv2_resnet50": "resnet50.tv2_in1k",
    "ssl_resnet50": "resnet50.fb_ssl_yfcc100m_ft_in1k",
    "swsl_resnet50": "resnet50.fb_swsl_ig1b_ft_in1k",
}

# bandwidth-limited subset of the Madry robust models (205 MB each)
MADRY = ["l2_eps0", "l2_eps0.1", "l2_eps1", "l2_eps3", "linf_eps1.0", "linf_eps4.0"]

URLS = {
    "resnet50_trained_on_SIN": "https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/6f41d2e86fc60566f78de64ecff35cc61eb6436f/resnet50_train_60_epochs-c8e5653e.pth.tar",
    "resnet50_trained_on_SIN_and_IN": "https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/60b770e128fffcbd8562a3ab3546c1a735432d03/resnet50_train_45_epochs_combined_IN_SF-2a0d100e.pth.tar",
    "resnet50_trained_on_SIN_and_IN_then_finetuned_on_IN": "https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/60b770e128fffcbd8562a3ab3546c1a735432d03/resnet50_finetune_60_epochs_lr_decay_after_30_start_resnet50_train_45_epochs_combined_IN_SF-ca06340c.pth.tar",
    "resnet50_moco_v3_1000ep": "https://dl.fbaipublicfiles.com/moco-v3/r-50-1000ep/linear-1000ep.pth.tar",
    "resnet50_prime": "https://zenodo.org/record/5801872/files/ResNet50_ImageNet_PRIME_noJSD.ckpt?download=1",
}
TWO_PART = {
    "resnet50_dino": ("https://dl.fbaipublicfiles.com/dino/dino_resnet50_pretrain/dino_resnet50_pretrain.pth",
                      "https://dl.fbaipublicfiles.com/dino/dino_resnet50_pretrain/dino_resnet50_linearweights.pth"),
    "resnet50_swav": ("https://dl.fbaipublicfiles.com/deepcluster/swav_800ep_pretrain.pth.tar",
                      "https://dl.fbaipublicfiles.com/deepcluster/swav_800ep_eval_linear.pth.tar"),
}
GDRIVE = {
    "resnet50_pixmix_180ep": "1cgKYXDym3wgquf-4hwr_Ra3qje6GNHPH",
    "resnet50_augmix_180ep": "1z-1V3rdFiwqSECz7Wkmn4VJVefJGJGiF",
    "resnet50_deepaugment": "1DPRElQnBG66nd7GUphVm1t-5NroL7t7k",
    "resnet50_deepaugment_augmix": "1QKmc_p6-qDkh51WvsaS9HKFv8bX5jLnP",
    "resnet50_noisymix": "1Na79fzPZ0Azg01h6kGn1Xu5NoWOElSuG",
    "resnet50_tsbias_tbias": "1tFy2Q28rAqqreaS-27jifpyPzlohKDPH",
    "resnet50_tsbias_debiased": "1r-OSfTtrlFhB9GPiQXUE1h6cqosaBePw",
    "resnet50_opticsaugment": "1y0MSlVfzZBKZQEiZF2FCOmsk-91miIHR",
}


def all_names():
    # order: cheap & diverse first
    names = list(TIMM_R50) + list(GDRIVE) + list(URLS) + list(TWO_PART)
    names += [f"robust_resnet50_{t}" for t in MADRY]
    return names


def _curl(url, out, tries=6):
    out = Path(out)
    if out.exists() and out.stat().st_size > 1_000_000:
        return True
    tmp = out.with_suffix(out.suffix + ".part")
    for _ in range(tries):
        r = subprocess.run(["curl", "-L", "-s", "-f", "-C", "-", "--retry", "3", "-o", str(tmp), url])
        if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1_000_000:
            tmp.rename(out)
            return True
        if r.returncode in (22,):  # http error, do not retry
            break
    return False


def _gdrive(fid, out):
    out = Path(out)
    if out.exists() and out.stat().st_size > 1_000_000:
        return True
    url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    return _curl(url, out)


def path_for(name):
    if name in TIMM_R50:
        return TIMM_DIR / TIMM_R50[name] / "model.safetensors"
    return ZOO / f"{name}.pth"


def download(name):
    if name in TIMM_R50:
        tag = TIMM_R50[name]
        d = TIMM_DIR / tag
        d.mkdir(parents=True, exist_ok=True)
        return _curl(f"{HF}/timm/{tag}/resolve/main/model.safetensors", d / "model.safetensors")
    if name.startswith("robust_resnet50_"):
        tag = name.replace("robust_", "")
        return _curl(f"{HF}/madrylab/robust-imagenet-models/resolve/main/{tag}.ckpt", ZOO / f"{name}.pth")
    if name in URLS:
        return _curl(URLS[name], ZOO / f"{name}.pth")
    if name in TWO_PART:
        a, b = TWO_PART[name]
        return _curl(a, ZOO / f"{name}.pth") and _curl(b, ZOO / f"{name}.head.pth")
    if name in GDRIVE:
        return _gdrive(GDRIVE[name], ZOO / f"{name}.pth")
    raise KeyError(name)


def load(name):
    """Return (model, mean, std) with model in eval mode taking [0,1] RGB input."""
    import torch
    import timm
    from safetensors.torch import load_file

    IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    model = timm.create_model("resnet50", pretrained=False)
    p = path_for(name)
    if name in TIMM_R50:
        sd = load_file(str(p))
        model.load_state_dict(sd)
        cfg = timm.models.get_pretrained_cfg(TIMM_R50[name])
        mean, std = (cfg.mean, cfg.std) if cfg is not None else (IMNET_MEAN, IMNET_STD)
        return model.eval(), mean, std
    st = torch.load(str(p), map_location="cpu", weights_only=False)
    if name.startswith("robust_resnet50_"):
        st = st["model"]
        st = {k.replace("module.model.", ""): v for k, v in st.items() if k.startswith("module.model.")}
        model.load_state_dict(st)
    elif name in TWO_PART:
        st = {k.replace("module.", ""): v for k, v in st.items()}
        model.load_state_dict(st, strict=False)
        head = torch.load(str(ZOO / f"{name}.head.pth"), map_location="cpu", weights_only=False)["state_dict"]
        head = {k.replace("module.linear.", "fc."): v for k, v in head.items()}
        model.load_state_dict(head, strict=False)
    else:
        for key in ("state_dict", "model_state_dict", "online_backbone"):
            if isinstance(st, dict) and key in st:
                st = st[key]
        st = {k.replace("module.", ""): v for k, v in st.items() if "aux_bn" not in k}
        missing, unexpected = model.load_state_dict(st, strict=False)
        bad = [m for m in missing if not m.endswith("num_batches_tracked")]
        if bad:
            raise RuntimeError(f"{name}: missing keys {bad[:5]}")
    return model.eval(), IMNET_MEAN, IMNET_STD


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        ZOO.mkdir(parents=True, exist_ok=True)
        for n in all_names():
            ok = download(n)
            print(("OK  " if ok else "FAIL"), n, flush=True)

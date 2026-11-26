"""Cross-architecture timm cohort (published IN / V2 / R / Sketch / A accuracies exist for all)."""
import csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / ".runtime" / "data" / "published"

CANDIDATES = """
resnet18.a1_in1k resnet34.a1_in1k resnet10t.c3_in1k convnext_atto.d2_in1k convnext_femto.d1_in1k
convnext_zepto_rms.ra4_e3600_r224_in1k convnextv2_atto.fcmae_ft_in1k deit_tiny_patch16_224.fb_in1k
deit_tiny_distilled_patch16_224.fb_in1k dla46_c.in1k dla46x_c.in1k efficientnet_b0.ra_in1k
efficientnet_lite0.ra_in1k lcnet_050.ra2_in1k mobilenetv2_050.lamb_in1k mobilenetv3_small_050.lamb_in1k
mobilenetv4_conv_small_050.e3000_r224_in1k pvt_v2_b0.in1k regnetx_002.pycls_in1k regnety_002.pycls_in1k
tf_efficientnetv2_b0.in1k xcit_nano_12_p16_224.fb_in1k convnext_tiny.fb_in1k
efficientnet_b0.ra4_e3600_r224_in1k regnety_016.tv2_in1k regnetx_016.tv2_in1k ghostnetv2_100.in1k
repvit_m1_5.dist_450e_in1k rexnet_100.nav_in1k mixnet_s.ft_in1k densenet121.ra_in1k
densenetblur121d.ra_in1k resnetblur50.bt_in1k dpn68b.ra_in1k mobileone_s1.apple_in1k fasternet_t1.in1k
starnet_s3.in1k hardcorenas_c.miil_green_in1k hrnet_w18_small_v2.ms_in1k skresnet18.ra_in1k
semnasnet_100.rmsp_in1k repvgg_a1.rvgg_in1k convnext_nano.in12k_ft_in1k convnextv2_nano.fcmae_ft_in22k_in1k
convnextv2_pico.fcmae_ft_in1k deit_small_patch16_224.fb_in1k deit3_small_patch16_224.fb_in22k_ft_in1k
deit3_small_patch16_224.fb_in1k vit_small_patch16_224.augreg_in21k_ft_in1k levit_conv_128.fb_dist_in1k
pit_xs_224.in1k coat_lite_mini.in1k tiny_vit_5m_224.dist_in22k_ft_in1k tiny_vit_11m_224.in1k
efficientformerv2_s1.snap_dist_in1k efficientvit_b1.r224_in1k poolformer_s12.sail_in1k convit_tiny.fb_in1k
cait_xxs24_224.fb_dist_in1k pvt_v2_b1.in1k swiftformer_s.dist_in1k mambaout_femto.in1k resmlp_12_224.fb_in1k
resmlp_12_224.fb_distilled_in1k gmlp_s16_224.ra3_in1k shvit_s2.in1k visformer_tiny.in1k
""".split()


def published():
    def rd(f):
        return {r["model"]: r for r in csv.DictReader(open(P / f))}
    tabs = {"in": "timm-imagenet.csv", "v2": "timm-imagenetv2-matched-frequency.csv",
            "r": "timm-imagenet-r.csv", "sketch": "timm-sketch.csv", "a": "timm-imagenet-a.csv"}
    out = {}
    data = {k: rd(f) for k, f in tabs.items()}
    for m in data["in"]:
        if all(m in d for d in data.values()):
            out[m] = {k: float(d[m]["top1"]) for k, d in data.items()}
            out[m]["params"] = float(data["in"][m]["param_count"].replace(",", ""))
            out[m]["img_size"] = int(data["in"][m]["img_size"])
    return out


def cohort():
    pub = published()
    return [m for m in CANDIDATES if m in pub]


if __name__ == "__main__":
    pub = published()
    missing = [m for m in CANDIDATES if m not in pub]
    print(len(cohort()), "in cohort; missing:", missing)

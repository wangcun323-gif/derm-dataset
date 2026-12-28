import torch
import torch.nn as nn
from torchvision import models as tv_models
from src.panderm_vit import build_panderm, load_panderm_weights

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

SUPPORTED_MODELS = [
    "resnet50",
    "convnext_small",
    "dinov2_vits14",
    "dinov2_vitb14",
    "dinov2_vitl14",
    "panderm_base",
    "panderm_large",
]

TIMM_MAP = {
    "resnet50": "resnet50.a1_in1k",
    "convnext_small": "convnext_small.fb_in22k_ft_in1k",
    "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
    "dinov2_vitl14": "vit_large_patch14_dinov2.lvd142m",
}


def build_model(
    model_name,
    num_classes=7,
    pretrained=True,
    pretrained_path=None,
    img_size=224,
    drop_path_rate=0.2,
    grad_checkpointing=False,
    linear_probe=False,
):
    model_name = model_name.lower()
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from: {SUPPORTED_MODELS}")

    if model_name in ("panderm_base", "panderm_large"):
        variant = "base" if model_name == "panderm_base" else "large"
        model = build_panderm(
            variant=variant,
            num_classes=num_classes,
            drop_path_rate=drop_path_rate,
            use_mean_pooling=True,
        )
        if pretrained_path:
            load_panderm_weights(model, pretrained_path)
        elif pretrained:
            raise ValueError(
                f"{model_name} requires --pretrained-path pointing to the downloaded official PanDerm .pth file "
                f"(or pass --no-pretrained for smoke testing)."
            )
        if grad_checkpointing:
            model.set_grad_checkpointing(True)

    elif HAS_TIMM:
        timm_id = TIMM_MAP[model_name]
        kwargs = {"pretrained": pretrained, "num_classes": num_classes}
        if "dinov2" in model_name:
            kwargs["img_size"] = img_size
            kwargs["dynamic_img_size"] = True
            kwargs["drop_path_rate"] = drop_path_rate
        elif "convnext" in model_name:
            kwargs["drop_path_rate"] = drop_path_rate

        model = timm.create_model(timm_id, **kwargs)
        if grad_checkpointing and hasattr(model, "set_grad_checkpointing"):
            model.set_grad_checkpointing(True)
    else:
        # Lightweight torchvision fallback (great for local CPU smoke testing without timm)
        if model_name == "resnet50":
            weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
            model = tv_models.resnet50(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_name == "convnext_small":
            weights = tv_models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
            model = tv_models.convnext_small(weights=weights)
            model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
        else:
            raise ImportError(
                f"Model '{model_name}' requires 'timm'. Install via: pip install timm"
            )

    if linear_probe:
        freeze_backbone(model)

    return model


def get_head_param_names(model):
    head_keywords = ("head.", "fc.", "classifier.")
    return {name for name, _ in model.named_parameters() if any(name.startswith(k) or f".{k}" in name for k in head_keywords)}


def freeze_backbone(model):
    head_names = get_head_param_names(model)
    for name, p in model.named_parameters():
        p.requires_grad = name in head_names


def build_optimizer_param_groups(model, lr, weight_decay=0.05, head_lr_mult=10.0):
    """
    Differential learning rate:
    - Backbone gets `lr`
    - Classification head gets `lr * head_lr_mult`
    - Bias / Norm / 1D params get weight_decay=0.0
    """
    head_names = get_head_param_names(model)
    groups = {
        "backbone_decay": [],
        "backbone_no_decay": [],
        "head_decay": [],
        "head_no_decay": [],
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = name in head_names
        no_decay = (p.ndim <= 1) or name.endswith(".bias") or ("pos_embed" in name) or ("cls_token" in name) or ("gamma_" in name)
        key = ("head_" if is_head else "backbone_") + ("no_decay" if no_decay else "decay")
        groups[key].append(p)

    param_groups = []
    if groups["backbone_decay"]:
        param_groups.append({"params": groups["backbone_decay"], "lr": lr, "weight_decay": weight_decay})
    if groups["backbone_no_decay"]:
        param_groups.append({"params": groups["backbone_no_decay"], "lr": lr, "weight_decay": 0.0})
    if groups["head_decay"]:
        param_groups.append({"params": groups["head_decay"], "lr": lr * head_lr_mult, "weight_decay": weight_decay})
    if groups["head_no_decay"]:
        param_groups.append({"params": groups["head_no_decay"], "lr": lr * head_lr_mult, "weight_decay": 0.0})
    return param_groups

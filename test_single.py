import os
import argparse
import numpy as np
import logging
from glob import glob
import warnings

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import cv2

from utils import setup_seed
from model.adapter import AdaptedCLIP
from model.clip import create_model
from dataset import DOMAINS
from forward_utils import (
    get_adapted_text_embedding,
    calculate_similarity_map,
)

warnings.filterwarnings("ignore")

# ---------------------------
# CPU threads setting
# ---------------------------
cpu_num = 4
os.environ["OMP_NUM_THREADS"] = str(cpu_num)
os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_num)
os.environ["MKL_NUM_THREADS"] = str(cpu_num)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_num)
os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_num)
torch.set_num_threads(cpu_num)
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ---------------------------
# visualization function
# ---------------------------
def visualize_single(img_path, pred_mask, save_path):
    """
    Save anomaly heatmap overlay
    """
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Cannot read image: {img_path}")

    pred_mask = pred_mask.astype(np.float32)
    pred_mask = (pred_mask - pred_mask.min()) / (pred_mask.max() - pred_mask.min() + 1e-6)

    img = cv2.resize(img, (pred_mask.shape[1], pred_mask.shape[0]))
    heatmap = cv2.applyColorMap((pred_mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, overlay)
    print(f"[Visualization] saved to: {save_path}")


# ---------------------------
# single image inference
# ---------------------------
def test_single_image(
    model: nn.Module,
    class_text_embeddings: torch.Tensor,
    img_path: str,
    device: str,
    img_size: int,
    dataset: str = "MVTec",
):
    """
    Return:
        pred_image: float (image-level anomaly score)
        pred_mask: np.ndarray [H,W] (pixel-level anomaly map)
    """
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711]
        ),
    ])

    img = Image.open(img_path).convert("RGB")
    image = preprocess(img).unsqueeze(0).to(device)  # [1, 3, H, W]

    with torch.no_grad():
        patch_features, det_feature = model(image)

        # image-level prediction
        pred_image = det_feature @ class_text_embeddings  # [1, 2]
        pred_image = (pred_image[:, 1] + 1) / 2
        pred_image = pred_image.item()

        # pixel-level prediction map
        patch_preds = []
        for f in patch_features:
            patch_pred = calculate_similarity_map(
                f,
                class_text_embeddings,
                img_size,
                test=True,
                domain=DOMAINS[dataset]
            )
            patch_preds.append(patch_pred)

        patch_preds = torch.cat(patch_preds, dim=1).sum(1)  # [1, H, W]
        pred_mask = patch_preds.squeeze(0).cpu().numpy()

    return pred_image, pred_mask


def main():
    parser = argparse.ArgumentParser("Single Image Testing for AdaptedCLIP")

    # model
    parser.add_argument("--model_name", type=str, default="ViT-L-14-336",
                        help="ViT-B-16-plus-240, ViT-L-14-336")
    parser.add_argument("--img_size", type=int, default=518)
    parser.add_argument("--relu", action="store_true")

    # dataset
    parser.add_argument("--dataset", type=str, default="MVTec")

    # adapter config
    parser.add_argument("--text_adapt_weight", type=float, default=0.1)
    parser.add_argument("--image_adapt_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_until", type=int, default=3)
    parser.add_argument("--image_adapt_until", type=int, default=6)

    # exp
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--save_path", type=str, default="ckpt/baseline")
    parser.add_argument("--visualize", action="store_true")

    # transformer feature dump
    parser.add_argument("--dump_transformer", action="store_true", help="print/save transformer feature maps")
    parser.add_argument("--dump_dir", type=str, default=None, help="dir to save dumped feature maps")
    parser.add_argument("--dump_attn", action="store_true", help="dump CLS->patch attention heatmaps")
    parser.add_argument("--dump_tokens", action="store_true", help="dump patch token feature maps")
    parser.add_argument("--dump_every", type=int, default=1)
    parser.add_argument("--dump_max_calls", type=int, default=1)
    parser.add_argument("--dump_layers", type=str, default=None, help="which ViT layers to dump tokens, e.g. 6,12,18,24 or 1-24")
    parser.add_argument("--dump_attn_layers", type=str, default=None, help="which ViT layers to dump attention, e.g. 6,12,18,24 or 1-24")

    # single image input
    parser.add_argument("--img_path", type=str, required=True, help="path of input image")
    parser.add_argument("--class_name", type=str, required=True, help="class name (e.g., capsule)")

    args = parser.parse_args()

    def _parse_layers(s):
        if s is None or str(s).strip() == "":
            return None
        s = str(s).strip()
        # ??: "6,12,18,24" ? "1-24" ??? "1-6,12,24"
        out = []
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                a = int(a.strip())
                b = int(b.strip())
                step = 1 if b >= a else -1
                out.extend(list(range(a, b + step, step)))
            else:
                out.append(int(part))
        # ?????
        out = sorted(set(out))
        return out

    dump_layers = _parse_layers(getattr(args, "dump_layers", None))
    dump_attn_layers = _parse_layers(getattr(args, "dump_attn_layers", None))

    # ---------------------------
    # setup
    # ---------------------------
    setup_seed(args.seed)
    os.makedirs(args.save_path, exist_ok=True)

    logger = logging.getLogger(__name__)
    logging.basicConfig(
        filename=os.path.join(args.save_path, "single_test.log"),
        encoding="utf-8",
        level=logging.INFO,
    )
    logger.info("args: %s", vars(args))

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")

    # ---------------------------
    # load CLIP model
    # ---------------------------
    clip_model = create_model(
        model_name=args.model_name,
        img_size=args.img_size,
        device=device,
        pretrained="openai",
        require_pretrained=True,
    )
    clip_model.eval()

    dump_attn = args.dump_attn
    dump_tokens = args.dump_tokens
    if args.dump_transformer and not (dump_attn or dump_tokens):
        dump_attn = True
        dump_tokens = True
    debug_dir = args.dump_dir
    if args.dump_transformer and debug_dir is None:
        debug_dir = os.path.join(args.save_path, "debug_transformer")

    model = AdaptedCLIP(
        clip_model=clip_model,
        text_adapt_weight=args.text_adapt_weight,
        image_adapt_weight=args.image_adapt_weight,
        text_adapt_until=args.text_adapt_until,
        image_adapt_until=args.image_adapt_until,
        relu=args.relu,
        debug=args.dump_transformer,
        debug_dir=debug_dir if args.dump_transformer else None,
        debug_dump_attn=dump_attn,
        debug_dump_tokens=dump_tokens,
        debug_every=args.dump_every,
        debug_max_calls=args.dump_max_calls,
        debug_layers=dump_layers,
        debug_attn_layers=dump_attn_layers,
    ).to(device)
    model.eval()

    # ---------------------------
    # load adapter checkpoints
    # ---------------------------
    # text adapter
    text_file = glob(os.path.join(args.save_path, "text_adapter.pth"))
    if len(text_file) > 0:
        checkpoint = torch.load(text_file[0], map_location="cpu")
        model.text_adapter.load_state_dict(checkpoint["text_adapter"])
        adapt_text = True
        logger.info("[Load] text adapter loaded: %s", text_file[0])
    else:
        adapt_text = False
        logger.info("[Load] text adapter not found, use clip text encoder")

    # image adapter (must exist)
    files = sorted(glob(os.path.join(args.save_path, "image_adapter_*.pth")))
    assert len(files) > 0, f"image adapter checkpoint not found in {args.save_path}"

    # 默认：加载最后一个 epoch 的 image adapter
    last_file = files[-1]
    checkpoint = torch.load(last_file, map_location="cpu")
    model.image_adapter.load_state_dict(checkpoint["image_adapter"])
    test_epoch = checkpoint.get("epoch", -1)
    logger.info("[Load] image adapter loaded: %s (epoch=%d)", last_file, test_epoch)

    print(f"[Info] Loaded image adapter from: {last_file}, epoch={test_epoch}")
    if adapt_text:
        print(f"[Info] Loaded text adapter from: {text_file[0]}")
    else:
        print(f"[Info] No text adapter found, using CLIP text encoder.")

    # ---------------------------
    # get text embeddings for all classes
    # ---------------------------
    with torch.no_grad():
        if adapt_text:
            text_embeddings = get_adapted_text_embedding(model, args.dataset, device)
        else:
            text_embeddings = get_adapted_text_embedding(clip_model, args.dataset, device)

    assert args.class_name in text_embeddings, (
        f"class_name={args.class_name} not found in text embeddings keys: {list(text_embeddings.keys())}"
    )
    class_text_embeddings = text_embeddings[args.class_name]

    # ---------------------------
    # inference
    # ---------------------------
    pred_image, pred_mask = test_single_image(
        model=model,
        class_text_embeddings=class_text_embeddings,
        img_path=args.img_path,
        device=device,
        img_size=args.img_size,
        dataset=args.dataset,
    )

    print("\n================ Single Image Test ================")
    print(f"Dataset: {args.dataset}")
    print(f"Class:   {args.class_name}")
    print(f"Image:   {args.img_path}")
    print(f"Score:   {pred_image:.6f}")
    print("==================================================\n")

    # ---------------------------
    # visualization
    # ---------------------------
    if args.visualize:
        save_dir = os.path.join(args.save_path, "single_vis")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, os.path.basename(args.img_path))
        visualize_single(args.img_path, pred_mask, save_path)


if __name__ == "__main__":
    main()

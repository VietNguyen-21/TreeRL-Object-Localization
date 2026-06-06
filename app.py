# app_tree_levels.py
# ============================================================
# Tree-RL Object Localization + Gradio Web App
# ============================================================

import os
import math
import argparse
import tempfile
from pathlib import Path
from functools import lru_cache
from collections import deque

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.ops as ops
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)

import gradio as gr


# ============================================================
# GLOBAL
# ============================================================

LEVEL_COLORS = {
    1: (255, 255, 255),
    2: (46, 204, 113),
    3: (241, 196, 15),
    4: (231, 76, 60),
    5: (52, 152, 219),
    6: (155, 89, 182),
    7: (230, 126, 34),
    8: (26, 188, 156),
    9: (236, 240, 241),
    10: (127, 140, 141),
}

ACTION_NAMES = [
    "scale_topleft",
    "scale_topright",
    "scale_bottomleft",
    "scale_bottomright",
    "scale_center",
    "trans_left",
    "trans_right",
    "trans_up",
    "trans_down",
    "trans_wider",
    "trans_narrower",
    "trans_taller",
    "trans_shorter",
]


# ============================================================
# BASIC TREE-RL FUNCTIONS
# ============================================================

def apply_action(window, action_id, sr=0.55, tr=0.25, img_w=1, img_h=1, min_box_size=10.0):
    x1, y1, x2, y2 = window.astype(np.float32)
    w = x2 - x1
    h = y2 - y1

    if action_id < 5:
        sw = w * sr
        sh = h * sr

        offsets = [
            (0.0, 0.0),
            (w - sw, 0.0),
            (0.0, h - sh),
            (w - sw, h - sh),
            ((w - sw) / 2.0, (h - sh) / 2.0),
        ]

        dx, dy = offsets[action_id]
        nx1 = x1 + dx
        ny1 = y1 + dy
        nx2 = nx1 + sw
        ny2 = ny1 + sh

    else:
        dx = w * tr
        dy = h * tr
        aid = action_id - 5

        if aid == 0:
            nx1, ny1, nx2, ny2 = x1 - dx, y1, x2 - dx, y2
        elif aid == 1:
            nx1, ny1, nx2, ny2 = x1 + dx, y1, x2 + dx, y2
        elif aid == 2:
            nx1, ny1, nx2, ny2 = x1, y1 - dy, x2, y2 - dy
        elif aid == 3:
            nx1, ny1, nx2, ny2 = x1, y1 + dy, x2, y2 + dy
        elif aid == 4:
            nx1, ny1, nx2, ny2 = x1 - dx, y1, x2 + dx, y2
        elif aid == 5:
            nx1, ny1, nx2, ny2 = x1 + dx, y1, x2 - dx, y2
        elif aid == 6:
            nx1, ny1, nx2, ny2 = x1, y1 - dy, x2, y2 + dy
        else:
            nx1, ny1, nx2, ny2 = x1, y1 + dy, x2, y2 - dy

    min_w = min(float(min_box_size), float(img_w))
    min_h = min(float(min_box_size), float(img_h))

    nx1 = max(0.0, min(float(nx1), float(img_w)))
    ny1 = max(0.0, min(float(ny1), float(img_h)))
    nx2 = max(0.0, min(float(nx2), float(img_w)))
    ny2 = max(0.0, min(float(ny2), float(img_h)))

    if nx2 < nx1:
        nx1, nx2 = nx2, nx1
    if ny2 < ny1:
        ny1, ny2 = ny2, ny1

    if nx2 - nx1 < min_w:
        cx = 0.5 * (nx1 + nx2)
        nx1 = cx - min_w / 2
        nx2 = cx + min_w / 2
        if nx1 < 0:
            nx2 -= nx1
            nx1 = 0.0
        if nx2 > img_w:
            nx1 -= nx2 - img_w
            nx2 = float(img_w)
        nx1 = max(0.0, nx1)

    if ny2 - ny1 < min_h:
        cy = 0.5 * (ny1 + ny2)
        ny1 = cy - min_h / 2
        ny2 = cy + min_h / 2
        if ny1 < 0:
            ny2 -= ny1
            ny1 = 0.0
        if ny2 > img_h:
            ny1 -= ny2 - img_h
            ny2 = float(img_h)
        ny1 = max(0.0, ny1)

    return np.array([nx1, ny1, nx2, ny2], dtype=np.float32)


def encode_history(history, history_len=50, num_actions=13):
    enc = np.zeros(history_len * num_actions, dtype=np.float32)
    recent = history[-history_len:]

    for i, action in enumerate(recent):
        enc[i * num_actions + int(action)] = 1.0

    return enc


def build_state(roi_feat, global_feat, history, history_len=50, num_actions=13):
    return np.concatenate([
        roi_feat,
        global_feat,
        encode_history(history, history_len, num_actions),
    ]).astype(np.float32)


def level_of_bfs_index(i):
    return int(math.floor(math.log2(i + 1))) + 1


def resize_like_training(img, cfg):
    resize_short = cfg.get("resize_short", None)
    resize_max = cfg.get("resize_max", None)

    if resize_short is None:
        return img, 1.0

    w, h = img.size
    short = min(w, h)
    long = max(w, h)

    scale = float(resize_short) / float(short)

    if resize_max is not None and round(scale * long) > resize_max:
        scale = float(resize_max) / float(long)

    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    if scale == 1.0:
        return img, 1.0

    return img.resize((new_w, new_h), Image.BILINEAR), scale


def clean_state_dict(state):
    clean = {}

    for k, v in state.items():
        if k.startswith("module."):
            clean[k[7:]] = v
        else:
            clean[k] = v

    return clean


def get_font(size=14, bold=False):
    candidates = [
        r"C:\Windows\Fonts\ARIALBD.TTF" if bold else r"C:\Windows\Fonts\ARIAL.TTF",
        r"C:\Windows\Fonts\CALIBRIB.TTF" if bold else r"C:\Windows\Fonts\CALIBRI.TTF",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]

    for p in candidates:
        if p and Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass

    return ImageFont.load_default()


# ============================================================
# TREE-RL MODEL
# ============================================================

class VGG16Extractor(nn.Module):
    def __init__(self, roi_size=7):
        super().__init__()
        self.roi_size = roi_size

        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)

        self.conv = nn.Sequential(*list(vgg.features.children())[:30])

        self.fc6_linear = nn.Linear(512 * roi_size * roi_size, 4096)
        self.fc6_relu = nn.ReLU(inplace=True)

        if roi_size == 7:
            self.fc6_linear.weight.data.copy_(vgg.classifier[0].weight.data)
            self.fc6_linear.bias.data.copy_(vgg.classifier[0].bias.data)

        for p in self.parameters():
            p.requires_grad = False

        self.eval()

    @property
    def fc6(self):
        return nn.Sequential(self.fc6_linear, self.fc6_relu)

    @torch.no_grad()
    def get_fmap(self, img):
        return self.conv(img)

    @torch.no_grad()
    def roi_feat(self, fmap, boxes, img_w, img_h):
        fH, fW = fmap.shape[2], fmap.shape[3]

        scale_x = float(fW) / float(img_w)
        scale_y = float(fH) / float(img_h)

        boxes_f = boxes.clone().float()
        boxes_f[:, [0, 2]] *= scale_x
        boxes_f[:, [1, 3]] *= scale_y

        boxes_f[:, 0::2].clamp_(0.0, float(fW))
        boxes_f[:, 1::2].clamp_(0.0, float(fH))

        batch_idx = torch.zeros(
            (boxes_f.shape[0], 1),
            dtype=boxes_f.dtype,
            device=boxes_f.device,
        )

        rois = torch.cat([batch_idx, boxes_f], dim=1)

        pooled = ops.roi_pool(
            fmap,
            rois,
            output_size=(self.roi_size, self.roi_size),
            spatial_scale=1.0,
        )

        x = pooled.reshape(boxes_f.shape[0], -1)
        x = self.fc6_linear(x)
        x = self.fc6_relu(x)

        return x

    @torch.no_grad()
    def global_feat(self, fmap, img_w, img_h):
        full_box = torch.tensor(
            [[0.0, 0.0, float(img_w), float(img_h)]],
            dtype=torch.float32,
            device=fmap.device,
        )
        return self.roi_feat(fmap, full_box, img_w, img_h)


class DynamicQNetwork(nn.Module):
    def __init__(self, state_dict):
        super().__init__()

        linear_indices = []

        for key in state_dict.keys():
            if key.startswith("net.") and key.endswith(".weight"):
                idx = int(key.split(".")[1])
                linear_indices.append(idx)

        linear_indices = sorted(linear_indices)

        if not linear_indices:
            raise RuntimeError("Không tìm thấy key dạng net.X.weight trong q_net state_dict.")

        layers = []

        for i, idx in enumerate(linear_indices):
            w = state_dict[f"net.{idx}.weight"]
            out_dim, in_dim = int(w.shape[0]), int(w.shape[1])

            layers.append(nn.Linear(in_dim, out_dim))

            if i != len(linear_indices) - 1:
                layers.append(nn.ReLU(inplace=True))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    @torch.no_grad()
    def two_best(self, state_1d):
        q = self.forward(state_1d.unsqueeze(0)).squeeze(0)
        best_scaling = int(torch.argmax(q[:5]).item())
        best_translation = int(torch.argmax(q[5:]).item()) + 5
        return best_scaling, best_translation


# ============================================================
# LOAD TREE-RL MODEL
# ============================================================

@lru_cache(maxsize=4)
def load_model_bundle(model_path_str, device_name):
    model_path = Path(model_path_str)

    if not model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy model: {model_path}")

    device = torch.device(device_name)

    payload = torch.load(model_path, map_location=device, weights_only=False)

    if isinstance(payload, dict) and "q_net" in payload:
        q_state = payload["q_net"]
        cfg = payload.get("cfg", {})
        metadata = payload
    elif isinstance(payload, dict):
        q_state = payload
        cfg = {}
        metadata = {}
    else:
        raise RuntimeError("Model file không hợp lệ. Cần file chứa q_net state_dict.")

    q_state = clean_state_dict(q_state)

    q_net = DynamicQNetwork(q_state).to(device)
    q_net.load_state_dict(q_state, strict=True)
    q_net.eval()

    roi_size = int(cfg.get("roi_pool_size", 7))
    extractor = VGG16Extractor(roi_size=roi_size).to(device)

    if isinstance(payload, dict) and payload.get("extractor_fc6") is not None:
        fc6_state = clean_state_dict(payload["extractor_fc6"])

        if "0.weight" in fc6_state:
            extractor.fc6_linear.weight.data.copy_(fc6_state["0.weight"].to(device))
            extractor.fc6_linear.bias.data.copy_(fc6_state["0.bias"].to(device))
        elif "fc6_linear.weight" in fc6_state:
            extractor.fc6_linear.weight.data.copy_(fc6_state["fc6_linear.weight"].to(device))
            extractor.fc6_linear.bias.data.copy_(fc6_state["fc6_linear.bias"].to(device))

    extractor.eval()

    return {
        "q_net": q_net,
        "extractor": extractor,
        "cfg": cfg,
        "metadata": metadata,
        "device": device,
    }


# ============================================================
# FAST R-CNN LABELER
# ============================================================

@lru_cache(maxsize=2)
def load_fast_rcnn_labeler(device_name):
    device = torch.device(device_name)

    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    categories = weights.meta["categories"]

    model = fasterrcnn_resnet50_fpn(
        weights=weights,
        box_score_thresh=0.0,
    ).to(device)

    model.eval()

    return model, categories


# ============================================================
# TREE SEARCH
# ============================================================

@torch.no_grad()
def image_to_tensor_tree_rl(img):
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225]),
    ])
    return transform(img).unsqueeze(0)


@torch.no_grad()
def roi_feature_np(extractor, fmap, box, img_w, img_h, device):
    box_t = torch.from_numpy(np.asarray([box], dtype=np.float32)).to(device)
    feat = extractor.roi_feat(fmap, box_t, img_w, img_h)
    return feat.squeeze(0).detach().cpu().numpy()


@torch.no_grad()
def global_feature_np(extractor, fmap, img_w, img_h):
    feat = extractor.global_feat(fmap, img_w, img_h)
    return feat.squeeze(0).detach().cpu().numpy()


@torch.no_grad()
def tree_search_with_trace(q_net, extractor, img, levels, cfg, device):
    img_w, img_h = img.size

    img_t = image_to_tensor_tree_rl(img).to(device)
    fmap = extractor.get_fmap(img_t)

    global_feat = global_feature_np(extractor, fmap, img_w, img_h)

    history_len = int(cfg.get("history_len", 50))
    num_actions = int(cfg.get("num_actions", 13))
    scaling_ratio = float(cfg.get("scaling_ratio", 0.55))
    trans_ratio = float(cfg.get("trans_ratio", 0.25))
    min_box_size = float(cfg.get("min_box_size", 10.0))

    proposals = []
    records = []

    root = np.array([0.0, 0.0, float(img_w), float(img_h)], dtype=np.float32)

    next_node_id = 0
    queue = deque()
    queue.append((0, -1, root, [], 1, -1, "root", "root"))

    while queue:
        node_id, parent_id, window, history, level, action_id, action_name, branch = queue.popleft()

        proposals.append(window.copy())

        records.append({
            "node_id": int(node_id),
            "parent_id": int(parent_id),
            "level": int(level),
            "branch": str(branch),
            "action_id": int(action_id),
            "action": str(action_name),
            "x1": float(window[0]),
            "y1": float(window[1]),
            "x2": float(window[2]),
            "y2": float(window[3]),
            "width": float(window[2] - window[0]),
            "height": float(window[3] - window[1]),
            "history": " ".join(str(int(a)) for a in history),
        })

        if level >= int(levels):
            continue

        roi_feat = roi_feature_np(extractor, fmap, window, img_w, img_h, device)
        state_np = build_state(roi_feat, global_feat, history, history_len, num_actions)
        state = torch.from_numpy(state_np).to(device)

        best_scaling, best_translation = q_net.two_best(state)

        for branch_name, child_action_id in [
            ("scaling", best_scaling),
            ("translation", best_translation),
        ]:
            next_window = apply_action(
                window,
                child_action_id,
                sr=scaling_ratio,
                tr=trans_ratio,
                img_w=img_w,
                img_h=img_h,
                min_box_size=min_box_size,
            )

            action_label = (
                ACTION_NAMES[child_action_id]
                if child_action_id < len(ACTION_NAMES)
                else str(child_action_id)
            )

            next_node_id += 1
            queue.append((
                next_node_id,
                node_id,
                next_window,
                history + [child_action_id],
                level + 1,
                child_action_id,
                action_label,
                branch_name,
            ))

    return proposals, pd.DataFrame(records)


# ============================================================
# FAST R-CNN ROI HEAD CLASSIFY TREE-RL BOXES
# ============================================================

@torch.no_grad()
def classify_tree_boxes_with_fast_rcnn(
    pil_img,
    proposal_boxes_np,
    device,
    score_thr=0.25,
    topk=20,
    remove_full_image_box=True,
    nms_thr=0.5,
):
    if proposal_boxes_np is None or len(proposal_boxes_np) == 0:
        return []

    device_name = str(device)
    fast_rcnn_model, categories = load_fast_rcnn_labeler(device_name)

    img = pil_img.convert("RGB")
    W, H = img.size

    img_tensor = TF.to_tensor(img).to(device)

    boxes = torch.as_tensor(
        proposal_boxes_np,
        dtype=torch.float32,
        device=device,
    )

    if remove_full_image_box and len(boxes) > 0:
        is_full = (
            (boxes[:, 0] <= 2)
            & (boxes[:, 1] <= 2)
            & (boxes[:, 2] >= W - 2)
            & (boxes[:, 3] >= H - 2)
        )

        keep_not_full = ~is_full
        boxes = boxes[keep_not_full]
        proposal_boxes_np = proposal_boxes_np[keep_not_full.detach().cpu().numpy()]

        if len(boxes) == 0:
            return []

    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, W)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, H)

    valid = (
        (boxes[:, 2] > boxes[:, 0] + 1)
        & (boxes[:, 3] > boxes[:, 1] + 1)
    )

    boxes = boxes[valid]
    proposal_boxes_np = proposal_boxes_np[valid.detach().cpu().numpy()]

    if len(boxes) == 0:
        return []

    images, _ = fast_rcnn_model.transform([img_tensor], None)

    original_size = img_tensor.shape[-2:]
    transformed_size = images.image_sizes[0]

    orig_h, orig_w = original_size
    new_h, new_w = transformed_size

    scale_y = float(new_h) / float(orig_h)
    scale_x = float(new_w) / float(orig_w)

    boxes_t = boxes.clone()
    boxes_t[:, [0, 2]] *= scale_x
    boxes_t[:, [1, 3]] *= scale_y

    features = fast_rcnn_model.backbone(images.tensors)

    if isinstance(features, torch.Tensor):
        features = {"0": features}

    proposals = [boxes_t]

    box_features = fast_rcnn_model.roi_heads.box_roi_pool(
        features,
        proposals,
        images.image_sizes,
    )

    box_features = fast_rcnn_model.roi_heads.box_head(box_features)
    class_logits, box_regression = fast_rcnn_model.roi_heads.box_predictor(box_features)

    probs = torch.softmax(class_logits, dim=1)

    scores, cls_ids = probs[:, 1:].max(dim=1)
    cls_ids = cls_ids + 1

    keep = torch.where(scores >= float(score_thr))[0]

    if len(keep) == 0:
        keep = torch.topk(scores, k=min(int(topk), len(scores))).indices

    keep_boxes = boxes[keep]
    keep_scores = scores[keep]

    if len(keep_boxes) > 0:
        nms_keep = ops.nms(keep_boxes, keep_scores, float(nms_thr))
        keep = keep[nms_keep]

    order = torch.argsort(scores[keep], descending=True)
    keep = keep[order][: int(topk)]

    detections = []

    for idx in keep.tolist():
        cls_id = int(cls_ids[idx].item())
        score = float(scores[idx].item())

        if cls_id < 0 or cls_id >= len(categories):
            continue

        label = categories[cls_id]

        if label == "__background__":
            continue

        detections.append({
            "box": proposal_boxes_np[idx].copy(),
            "label": label,
            "score": score,
            "class_id": cls_id,
            "proposal_index": idx,
        })

    return detections


# ============================================================
# VISUALIZATION HELPERS
# ============================================================

def draw_text_box(draw, xy, text, fill, font):
    x, y = xy

    try:
        bbox = draw.textbbox((x, y), text, font=font)
        draw.rectangle(
            [bbox[0] - 3, bbox[1] - 3, bbox[2] + 3, bbox[3] + 3],
            fill=fill,
        )
    except Exception:
        pass

    draw.text((x, y), text, fill=(255, 255, 255), font=font)


def draw_boxes_and_labels(
    img,
    proposals,
    detections,
    max_level,
    draw_mode="Hide root",
    line_width=3,
    show_tree_boxes=True,
    show_labels=True,
):
    canvas = img.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)

    font = get_font(14, bold=True)
    font_small = get_font(11, bold=False)

    W, H = canvas.size

    if show_tree_boxes:
        for i, box in enumerate(proposals):
            level = level_of_bfs_index(i)

            if level > max_level:
                continue

            if draw_mode == "Final level only" and level != max_level:
                continue

            if draw_mode == "Hide root" and level == 1:
                continue

            color = LEVEL_COLORS.get(level, (255, 255, 255))

            x1, y1, x2, y2 = [float(v) for v in box]

            is_full = (
                abs(x1 - 0) < 2
                and abs(y1 - 0) < 2
                and abs(x2 - W) < 2
                and abs(y2 - H) < 2
            )

            if draw_mode == "Hide root" and is_full:
                continue

            for k in range(int(line_width)):
                draw.rectangle(
                    [x1 - k, y1 - k, x2 + k, y2 + k],
                    outline=color,
                )

            if level >= 2:
                label = f"L{level}"
                draw.rectangle([x1, max(0, y1 - 16), x1 + 36, y1], fill=color)
                draw.text([x1 + 3, max(0, y1 - 15)], label, fill=(0, 0, 0), font=font_small)

    if show_labels and detections:
        det_col = (0, 255, 80)

        for det in detections:
            box = det["box"]
            label = det["label"]
            score = det["score"]

            x1, y1, x2, y2 = [float(v) for v in box]

            for k in range(max(3, int(line_width) + 1)):
                draw.rectangle(
                    [x1 - k, y1 - k, x2 + k, y2 + k],
                    outline=det_col,
                )

            text = f"{label} {score:.2f}"
            draw_text_box(
                draw,
                (x1 + 4, max(0, y1 + 4)),
                text,
                fill=(0, 120, 40),
                font=font,
            )

    return canvas


def draw_tree_level_walkthrough(
    img,
    proposals,
    trace_df,
    selected_level,
    cumulative=True,
    line_width=3,
):
    selected_level = int(selected_level)

    canvas = img.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = get_font(13, bold=True)
    font_small = get_font(11, bold=False)

    if trace_df is None or len(trace_df) == 0:
        return canvas

    df = trace_df.copy()

    if cumulative:
        show_df = df[df["level"] <= selected_level].copy()
    else:
        show_df = df[df["level"] == selected_level].copy()

    if cumulative:
        shown_ids = set(show_df["node_id"].astype(int).tolist())
        edge_df = show_df[(show_df["parent_id"].astype(int) >= 0)].copy()

        for _, row in edge_df.iterrows():
            parent_id = int(row["parent_id"])

            if parent_id not in shown_ids:
                continue

            parent_rows = df[df["node_id"].astype(int) == parent_id]
            if parent_rows.empty:
                continue

            pr = parent_rows.iloc[0]

            px = 0.5 * (float(pr["x1"]) + float(pr["x2"]))
            py = 0.5 * (float(pr["y1"]) + float(pr["y2"]))
            cx = 0.5 * (float(row["x1"]) + float(row["x2"]))
            cy = 0.5 * (float(row["y1"]) + float(row["y2"]))

            draw.line([px, py, cx, cy], fill=(180, 180, 180), width=1)

    for _, row in show_df.iterrows():
        lvl = int(row["level"])
        if lvl == 1 and selected_level > 1:
            width = 1
        else:
            width = int(line_width)

        color = LEVEL_COLORS.get(lvl, (255, 255, 255))

        x1, y1, x2, y2 = [float(row[c]) for c in ["x1", "y1", "x2", "y2"]]

        for k in range(width):
            draw.rectangle(
                [x1 - k, y1 - k, x2 + k, y2 + k],
                outline=color,
            )

        node_id = int(row["node_id"])
        branch = str(row["branch"])
        action = str(row["action"])

        if branch == "scaling":
            tag = f"N{node_id} L{lvl} S"
        elif branch == "translation":
            tag = f"N{node_id} L{lvl} T"
        else:
            tag = f"N{node_id} L{lvl}"

        tx, ty = x1 + 3, max(0, y1 + 3)

        try:
            bbox = draw.textbbox((tx, ty), tag, font=font_small)
            draw.rectangle(
                [bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2],
                fill=color,
            )
        except Exception:
            pass

        draw.text((tx, ty), tag, fill=(0, 0, 0), font=font_small)

        if lvl == selected_level and lvl > 1:
            action_text = action.replace("scale_", "S:").replace("trans_", "T:")
            draw.text((tx, ty + 14), action_text, fill=(255, 255, 255), font=font_small)

    title = (
        f"Tree-RL level {selected_level} "
        f"({'cumulative' if cumulative else 'current level only'})"
    )

    try:
        bbox = draw.textbbox((8, 8), title, font=font)
        draw.rectangle([bbox[0]-4, bbox[1]-4, bbox[2]+4, bbox[3]+4], fill=(0, 0, 0))
    except Exception:
        pass

    draw.text((8, 8), title, fill=(255, 255, 255), font=font)

    return canvas


def make_tree_level_gallery(img, proposals, trace_df, levels, cumulative=True, line_width=3):
    gallery = []

    for lvl in range(1, int(levels) + 1):
        frame = draw_tree_level_walkthrough(
            img=img,
            proposals=proposals,
            trace_df=trace_df,
            selected_level=lvl,
            cumulative=cumulative,
            line_width=line_width,
        )

        n_nodes = int((trace_df["level"] == lvl).sum()) if trace_df is not None and len(trace_df) else 0
        caption = f"Level {lvl} — {n_nodes} node(s)"

        gallery.append((frame, caption))

    return gallery


# ============================================================
# TREE DIAGRAM WITH NODE IMAGES
# ============================================================

def _safe_font(size=18, bold=False):
    return get_font(size=size, bold=bold)


def _clip_box(box, W, H):
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = max(0.0, min(x1, W - 1))
    y1 = max(0.0, min(y1, H - 1))
    x2 = max(1.0, min(x2, W))
    y2 = max(1.0, min(y2, H))

    if x2 <= x1 + 1:
        x2 = min(W, x1 + 2)
    if y2 <= y1 + 1:
        y2 = min(H, y1 + 2)

    return [x1, y1, x2, y2]


def _crop_node_thumbnail(pil_img, box, pad_ratio=0.05):
    W, H = pil_img.size
    x1, y1, x2, y2 = _clip_box(box, W, H)

    bw = x2 - x1
    bh = y2 - y1

    px = bw * pad_ratio
    py = bh * pad_ratio

    x1 = max(0, int(round(x1 - px)))
    y1 = max(0, int(round(y1 - py)))
    x2 = min(W, int(round(x2 + px)))
    y2 = min(H, int(round(y2 + py)))

    return pil_img.crop((x1, y1, x2, y2))


def _node_title_from_row(row):
    lvl = int(row["level"])
    nid = int(row["node_id"])
    if lvl == 1:
        return "ROOT"
    return f"N{nid}  L{lvl}"


def _node_branch_short(branch):
    branch = str(branch).lower()
    if branch == "scaling":
        return "S"
    if branch == "translation":
        return "T"
    return "ROOT"


def _node_color_from_branch(branch):
    branch = str(branch).lower()
    if branch == "scaling":
        return (40, 215, 120)
    if branch == "translation":
        return (245, 150, 40)
    return (235, 235, 235)


def _make_node_preview(pil_img, box, thumb_size=(176, 110), border_color=(255, 255, 255)):
    crop = _crop_node_thumbnail(pil_img, box)
    thumb = ImageOps.fit(crop.convert("RGB"), thumb_size, method=Image.Resampling.LANCZOS)
    thumb = ImageOps.expand(thumb, border=3, fill=border_color)
    return thumb


def draw_tree_diagram_with_images(
    pil_img,
    trace_df,
    selected_level,
    bg_color=(10, 10, 20),
):
    if trace_df is None or len(trace_df) == 0:
        out = Image.new("RGB", (1200, 400), bg_color)
        draw = ImageDraw.Draw(out)
        draw.text((40, 40), "No tree trace available", fill="white", font=_safe_font(28, bold=True))
        return out

    df = trace_df.copy()
    df = df[df["level"] <= int(selected_level)].copy()
    df = df.sort_values(["level", "node_id"]).reset_index(drop=True)

    if len(df) == 0:
        out = Image.new("RGB", (1200, 400), bg_color)
        draw = ImageDraw.Draw(out)
        draw.text((40, 40), "No nodes at selected level", fill="white", font=_safe_font(28, bold=True))
        return out

    by_level = {}
    for lvl in sorted(df["level"].unique().tolist()):
        by_level[int(lvl)] = df[df["level"] == lvl].copy()

    max_level = int(df["level"].max())
    max_nodes_in_row = max(len(g) for _, g in by_level.items())

    card_w = 220
    card_h = 205
    thumb_w = 176
    thumb_h = 110

    x_gap = 60
    y_gap = 80

    left_pad = 150
    right_pad = 100
    top_pad = 120
    bottom_pad = 60

    width = max(
        1700,
        left_pad + right_pad + max_nodes_in_row * card_w + max(0, max_nodes_in_row - 1) * x_gap
    )
    height = top_pad + bottom_pad + max_level * card_h + max(0, max_level - 1) * y_gap

    canvas = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(canvas)

    title_font = _safe_font(28, bold=True)
    text_font = _safe_font(18, bold=True)
    small_font = _safe_font(14, bold=False)

    draw.text(
        (24, 18),
        f"Tree-RL branching diagram — level {selected_level} (root → selected level)",
        fill=(245, 245, 245),
        font=title_font,
    )

    draw.rectangle((24, 58, 44, 76), fill=(40, 215, 120))
    draw.text((52, 56), "scaling branch", fill=(230, 230, 230), font=small_font)

    draw.rectangle((185, 58, 205, 76), fill=(245, 150, 40))
    draw.text((213, 56), "translation branch", fill=(230, 230, 230), font=small_font)

    draw.text(
        (390, 56),
        "Each node shows the image crop corresponding to that proposal box",
        fill=(210, 210, 210),
        font=small_font,
    )

    pos = {}

    for lvl in range(1, max_level + 1):
        row = by_level.get(lvl, None)
        if row is None or len(row) == 0:
            continue

        n = len(row)
        row_width = n * card_w + max(0, n - 1) * x_gap
        start_x = (width - row_width) // 2
        y = top_pad + (lvl - 1) * (card_h + y_gap)

        draw.text((24, y + 10), f"L{lvl}: {n} node(s)", fill=(210, 210, 210), font=text_font)

        for i, (_, r) in enumerate(row.iterrows()):
            x = start_x + i * (card_w + x_gap)
            pos[int(r["node_id"])] = (x, y)

    # Draw edges first
    for _, row in df.iterrows():
        nid = int(row["node_id"])
        pid = int(row["parent_id"])
        lvl = int(row["level"])

        if lvl == 1 or pid < 0:
            continue

        if pid not in pos or nid not in pos:
            continue

        px, py = pos[pid]
        cx, cy = pos[nid]

        parent_center = (px + card_w // 2, py + card_h)
        child_center = (cx + card_w // 2, cy)

        edge_color = _node_color_from_branch(row["branch"])

        draw.line([parent_center, child_center], fill=edge_color, width=4)

        mx = (parent_center[0] + child_center[0]) // 2
        my = (parent_center[1] + child_center[1]) // 2

        r = 13
        draw.ellipse((mx - r, my - r, mx + r, my + r), outline=edge_color, width=2, fill=bg_color)
        branch_char = _node_branch_short(row["branch"])
        draw.text((mx - 5, my - 9), branch_char, fill=edge_color, font=small_font)

    # Draw node cards
    for _, row in df.iterrows():
        nid = int(row["node_id"])
        if nid not in pos:
            continue

        x, y = pos[nid]
        lvl = int(row["level"])
        border_color = _node_color_from_branch(row["branch"])

        fill_color = (28, 30, 42)
        if lvl == 1:
            fill_color = (70, 72, 85)
            border_color = (235, 235, 235)
        elif str(row["branch"]).lower() == "scaling":
            fill_color = (35, 80, 55)
        elif str(row["branch"]).lower() == "translation":
            fill_color = (95, 60, 20)

        draw.rounded_rectangle(
            (x, y, x + card_w, y + card_h),
            radius=12,
            outline=border_color,
            width=3,
            fill=fill_color,
        )

        title = _node_title_from_row(row)
        draw.text((x + 12, y + 8), title, fill=(245, 245, 245), font=text_font)

        if lvl == 1:
            sub = "full image"
        else:
            branch_char = _node_branch_short(row["branch"])
            action_text = str(row["action"])
            action_text = action_text.replace("scale_", "S:")
            action_text = action_text.replace("trans_", "T:")
            sub = f"{branch_char}: {action_text}"

        draw.text((x + 12, y + 32), sub, fill=(225, 225, 225), font=small_font)

        bbox = [
            float(row["x1"]),
            float(row["y1"]),
            float(row["x2"]),
            float(row["y2"]),
        ]

        thumb = _make_node_preview(
            pil_img,
            bbox,
            thumb_size=(thumb_w, thumb_h),
            border_color=border_color,
        )
        canvas.paste(thumb, (x + 18, y + 56))

        bbox_text = f"[{int(round(bbox[0]))}, {int(round(bbox[1]))}, {int(round(bbox[2]))}, {int(round(bbox[3]))}]"
        draw.text((x + 12, y + 176), bbox_text, fill=(185, 185, 185), font=small_font)

    return canvas


# ============================================================
# DATAFRAME / CSV HELPERS
# ============================================================

def proposals_to_original_df(df, scale):
    df2 = df.copy()

    if scale == 1.0:
        df2["x1_orig"] = df2["x1"]
        df2["y1_orig"] = df2["y1"]
        df2["x2_orig"] = df2["x2"]
        df2["y2_orig"] = df2["y2"]
        df2["width_orig"] = df2["width"]
        df2["height_orig"] = df2["height"]
        return df2

    for c in ["x1", "x2", "width"]:
        df2[c + "_orig"] = df2[c] / scale

    for c in ["y1", "y2", "height"]:
        df2[c + "_orig"] = df2[c] / scale

    return df2


def detections_to_df(detections, scale):
    rows = []

    for d in detections:
        box = d["box"]
        x1, y1, x2, y2 = [float(v) for v in box]

        row = {
            "label": d["label"],
            "score": float(d["score"]),
            "class_id": int(d["class_id"]),
            "proposal_index": int(d["proposal_index"]),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
        }

        if scale == 1.0:
            row.update({
                "x1_orig": x1,
                "y1_orig": y1,
                "x2_orig": x2,
                "y2_orig": y2,
            })
        else:
            row.update({
                "x1_orig": x1 / scale,
                "y1_orig": y1 / scale,
                "x2_orig": x2 / scale,
                "y2_orig": y2 / scale,
            })

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# MAIN INFERENCE
# ============================================================

def run_demo(
    input_image,
    model_path,
    device_name,
    levels,
    draw_mode,
    line_width,
    show_tree_boxes,
    show_labels,
    score_thr,
    topk,
    inspect_level,
    cumulative_tree_demo,
):
    if input_image is None:
        raise gr.Error("Hãy upload, kéo thả hoặc Ctrl+V một ảnh vào ô input.")

    if not model_path:
        raise gr.Error("Hãy nhập đường dẫn model.")

    model_path = str(model_path)

    bundle = load_model_bundle(model_path, device_name)

    q_net = bundle["q_net"]
    extractor = bundle["extractor"]
    cfg = bundle["cfg"]
    metadata = bundle["metadata"]
    device = bundle["device"]

    levels = int(levels)
    inspect_level = max(1, min(int(inspect_level), levels))

    img_orig = input_image.convert("RGB")
    img_input, scale = resize_like_training(img_orig, cfg)

    proposals, prop_df = tree_search_with_trace(
        q_net=q_net,
        extractor=extractor,
        img=img_input,
        levels=levels,
        cfg=cfg,
        device=device,
    )

    proposal_boxes_np = np.asarray(proposals, dtype=np.float32)

    detections = []

    if bool(show_labels):
        detections = classify_tree_boxes_with_fast_rcnn(
            pil_img=img_input,
            proposal_boxes_np=proposal_boxes_np,
            device=device,
            score_thr=float(score_thr),
            topk=int(topk),
            remove_full_image_box=(draw_mode == "Hide root"),
            nms_thr=0.5,
        )

    vis_img = draw_boxes_and_labels(
        img=img_input,
        proposals=proposals,
        detections=detections,
        max_level=levels,
        draw_mode=draw_mode,
        line_width=int(line_width),
        show_tree_boxes=bool(show_tree_boxes),
        show_labels=bool(show_labels),
    )

    level_img = draw_tree_level_walkthrough(
        img=img_input,
        proposals=proposals,
        trace_df=prop_df,
        selected_level=inspect_level,
        cumulative=bool(cumulative_tree_demo),
        line_width=int(line_width),
    )

    tree_diagram_img = draw_tree_diagram_with_images(
        pil_img=img_input,
        trace_df=prop_df,
        selected_level=inspect_level,
    )

    level_gallery = make_tree_level_gallery(
        img=img_input,
        proposals=proposals,
        trace_df=prop_df,
        levels=levels,
        cumulative=bool(cumulative_tree_demo),
        line_width=int(line_width),
    )

    prop_df_out = proposals_to_original_df(prop_df, scale)
    det_df = detections_to_df(detections, scale)

    info = {
        "model_path": str(model_path),
        "device": str(device),
        "levels": levels,
        "inspect_level": inspect_level,
        "num_proposals": len(proposals),
        "num_labeled_boxes": len(detections),
        "tree_demo_mode": "cumulative" if cumulative_tree_demo else "current level only",
        "label_mode": "pretrained Faster R-CNN ROI head",
        "original_image_size": {"width": img_orig.size[0], "height": img_orig.size[1]},
        "model_image_size": {"width": img_input.size[0], "height": img_input.size[1]},
        "scale": float(scale),
        "cfg": cfg,
    }

    if isinstance(metadata, dict):
        for key in [
            "source_checkpoint",
            "selected_metric",
            "selected_metric_value",
            "epoch",
            "global_step",
            "architecture",
            "recall_L5_all_iou05",
            "recall_L6_all_iou05",
            "paper_L5",
            "paper_L6",
        ]:
            if key in metadata:
                info[key] = metadata[key]

    with tempfile.NamedTemporaryFile(delete=False, suffix="_proposals_trace.csv") as tmp:
        prop_csv_path = tmp.name
        prop_df_out.to_csv(prop_csv_path, index=False)

    with tempfile.NamedTemporaryFile(delete=False, suffix="_detections.csv") as tmp:
        det_csv_path = tmp.name
        det_df.to_csv(det_csv_path, index=False)

    if detections:
        top_labels = ", ".join([f"{d['label']}:{d['score']:.2f}" for d in detections[:5]])
    else:
        top_labels = "Không có label vượt threshold."

    summary_md = (
        f"### Kết quả\n"
        f"- **Ảnh gốc:** {img_orig.size[0]} × {img_orig.size[1]}\n"
        f"- **Ảnh model:** {img_input.size[0]} × {img_input.size[1]}\n"
        f"- **Scale:** {scale:.3f}\n"
        f"- **Levels:** {levels}\n"
        f"- **Inspect level:** {inspect_level}\n"
        f"- **Số Tree-RL proposals:** {len(proposals)}\n"
        f"- **Số labeled boxes:** {len(detections)}\n"
        f"- **Top labels:** {top_labels}\n"
        f"\n"
        f"> Tab `Tree by Levels` hiện cả **overlay theo tầng** lẫn **sơ đồ cây có thumbnail ảnh ở từng node**."
    )

    return (
        vis_img,
        level_img,
        tree_diagram_img,
        level_gallery,
        prop_df_out,
        det_df,
        info,
        prop_csv_path,
        det_csv_path,
        summary_md,
    )


# ============================================================
# UI
# ============================================================

def build_app(default_model_path, default_share=True, server_name="0.0.0.0", server_port=7860):
    device_choices = ["cpu"]
    if torch.cuda.is_available():
        device_choices = ["cuda", "cpu"]

    custom_css = """
    #image_input {
        min-height: 360px !important;
        border: 2px dashed #7B1FA2 !important;
        border-radius: 14px !important;
    }
    #title {
        text-align: center;
        font-size: 2.1rem;
        font-weight: 800;
        background: linear-gradient(90deg,#1976D2,#7B1FA2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    #subtitle {
        text-align: center;
        color: #666;
        margin-bottom: 1rem;
    }
    footer {visibility: hidden;}
    """

    with gr.Blocks(title="Tree-RL Object Localization + Labels") as demo:
        gr.HTML("<div id='title'>🌳 Tree-RL Object Localization + Labels</div>")
        gr.HTML(
            "<div id='subtitle'>Drag/drop, click upload, or Ctrl+V paste image. "
            "Tree-RL generates proposals; Faster R-CNN ROI head assigns demo labels.</div>"
        )

        with gr.Row():
            with gr.Column(scale=1):
                model_path = gr.Textbox(
                    label="Đường dẫn model Tree-RL checkpoint",
                    value=default_model_path,
                    placeholder=r"D:\TreeRL_21\checkpoints_q4096_rmsprop_left_history\epoch_025.pth",
                )

                device_name = gr.Dropdown(
                    label="Thiết bị",
                    choices=device_choices,
                    value=device_choices[0],
                )

                levels = gr.Slider(
                    label="Tree levels",
                    minimum=3,
                    maximum=8,
                    step=1,
                    value=6,
                    info="L=5 -> 31 proposals, L=6 -> 63 proposals",
                )

                draw_mode = gr.Radio(
                    label="Hiển thị proposal boxes",
                    choices=["All levels", "Final level only", "Hide root"],
                    value="Hide root",
                )

                line_width = gr.Slider(
                    label="Độ dày box",
                    minimum=1,
                    maximum=6,
                    step=1,
                    value=3,
                )

                show_tree_boxes = gr.Checkbox(
                    label="Show Tree-RL proposal boxes",
                    value=True,
                )

                show_labels = gr.Checkbox(
                    label="Show object labels",
                    value=True,
                )

                score_thr = gr.Slider(
                    label="Label score threshold",
                    minimum=0.05,
                    maximum=0.95,
                    step=0.05,
                    value=0.25,
                )

                topk = gr.Slider(
                    label="Max labeled boxes",
                    minimum=1,
                    maximum=50,
                    step=1,
                    value=20,
                )

                inspect_level = gr.Slider(
                    label="Inspect tree level",
                    minimum=1,
                    maximum=8,
                    step=1,
                    value=4,
                    info="Dùng để xem cây hoạt động tới tầng nào.",
                )

                cumulative_tree_demo = gr.Checkbox(
                    label="Tree demo: show cumulative levels",
                    value=True,
                    info="Bật: hiện từ root tới level đang xem. Tắt: chỉ hiện level đang xem.",
                )

                run_btn = gr.Button("🚀 Run Demo", variant="primary")

            with gr.Column(scale=2):
                image_input = gr.Image(
                    label="Drop / Click / Ctrl+V image here",
                    type="pil",
                    sources=["upload", "clipboard", "webcam"],
                    height=380,
                    elem_id="image_input",
                )

        with gr.Row():
            with gr.Column(scale=2):
                output_image = gr.Image(label="Output: boxes + labels", type="pil")
            with gr.Column(scale=2):
                output_level_image = gr.Image(label="Tree level walkthrough", type="pil")
            with gr.Column(scale=1):
                summary_md = gr.Markdown()

        with gr.Tabs():
            with gr.Tab("Tree by Levels"):
                output_tree_diagram = gr.Image(
                    label="Tree diagram with node images",
                    type="pil",
                    height=620,
                )

                output_level_gallery = gr.Gallery(
                    label="Level-by-level frames",
                    columns=2,
                    height=520,
                    object_fit="contain",
                )

                gr.Markdown(
                    """
                    **Cách đọc**
                    - Mỗi node sinh ra 2 nhánh:
                      - **scaling**
                      - **translation**
                    - Trong sơ đồ cây:
                      - **mỗi node có thumbnail ảnh** chính là crop theo bbox của node đó
                      - màu **xanh** = scaling branch
                      - màu **cam** = translation branch
                    """
                )

            with gr.Tab("Proposal Boxes"):
                output_prop_df = gr.Dataframe(label="Tree-RL proposals / trace")

            with gr.Tab("Detection Labels"):
                output_det_df = gr.Dataframe(label="Detected labels from Faster R-CNN ROI head")

            with gr.Tab("Model / Run Info"):
                output_json = gr.JSON(label="Info")

            with gr.Tab("Download CSV"):
                output_prop_file = gr.File(label="Download proposals CSV")
                output_det_file = gr.File(label="Download detections CSV")

            with gr.Tab("Hướng dẫn"):
                gr.Markdown(
                    """
                    ### Cách dùng
                    - Kéo thả ảnh vào ô input.
                    - Hoặc click để chọn file.
                    - Hoặc copy ảnh rồi Ctrl+V vào ô input.
                    - `Tree levels`:
                      - L=5 → 31 proposals
                      - L=6 → 63 proposals
                    - `Inspect tree level`:
                      - chọn tầng muốn xem trong sơ đồ cây
                    - Tab `Tree by Levels`:
                      - **Tree level walkthrough**: overlay box trên ảnh
                      - **Tree diagram with node images**: sơ đồ cây thật, có thumbnail tại từng node

                    ### Lưu ý
                    - Tree-RL model sinh proposal boxes.
                    - Mỗi node sinh 2 nhánh: best scaling action và best translation action.
                    - Nhãn object trong app này dùng pretrained Faster R-CNN ROI head để demo.
                    """
                )

        inputs = [
            image_input,
            model_path,
            device_name,
            levels,
            draw_mode,
            line_width,
            show_tree_boxes,
            show_labels,
            score_thr,
            topk,
            inspect_level,
            cumulative_tree_demo,
        ]

        outputs = [
            output_image,
            output_level_image,
            output_tree_diagram,
            output_level_gallery,
            output_prop_df,
            output_det_df,
            output_json,
            output_prop_file,
            output_det_file,
            summary_md,
        ]

        run_btn.click(
            fn=run_demo,
            inputs=inputs,
            outputs=outputs,
        )

        image_input.change(
            fn=run_demo,
            inputs=inputs,
            outputs=outputs,
        )

    demo.queue().launch(
        share=default_share,
        server_name=server_name,
        server_port=int(server_port),
        show_error=True,
        theme=gr.themes.Soft(),
        css=custom_css,
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        default="best_model.pth",
        help="Path to Tree-RL checkpoint",
    )

    parser.add_argument(
        "--no-share",
        action="store_true",
        help="Disable public Gradio share link",
    )

    parser.add_argument(
        "--share",
        action="store_true",
        help="Enable public Gradio share link",
    )

    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=7860,
    )

    args = parser.parse_args()

    share_flag = True

    if args.no_share:
        share_flag = False

    if args.share:
        share_flag = True

    if os.environ.get("GRADIO_SHARE", "").strip() == "1":
        share_flag = True

    model_path = str(Path(args.model))

    print("Tree-RL Public Web App")
    print("  model :", model_path)
    print("  share :", share_flag)
    print("  url   : http://localhost:%d" % args.port)
    print()

    build_app(
        default_model_path=model_path,
        default_share=share_flag,
        server_name=args.host,
        server_port=args.port,
    )
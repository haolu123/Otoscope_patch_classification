#%%
import os
import json
import ntpath

import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from sklearn.mixture import GaussianMixture
from skimage import exposure
import joblib
import imageio  # <--- Added imageio
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from config import (
    LOGISTIC_MODEL_PATH as CONFIG_LOGISTIC_MODEL_PATH,
    MODEL_WEIGHTS as CONFIG_MODEL_WEIGHTS,
    OUTPUT_FRAMES_ROOT as CONFIG_OUTPUT_FRAMES_ROOT,
    UPDATED_ANNOTATIONS_MOBERLY_JSON,
    UPDATED_ANNOTATIONS_WITH_FRAMES_JSON,
)
# ============================================================
# CONFIG
# ============================================================

ANNOTATIONS_IN = str(UPDATED_ANNOTATIONS_MOBERLY_JSON)
ANNOTATIONS_OUT = str(UPDATED_ANNOTATIONS_WITH_FRAMES_JSON)

OUTPUT_FRAMES_ROOT = str(CONFIG_OUTPUT_FRAMES_ROOT)

MODEL_WEIGHTS = str(CONFIG_MODEL_WEIGHTS)
LOGISTIC_MODEL_PATH = str(CONFIG_LOGISTIC_MODEL_PATH)

EPS = 1e-8

# Ensure annotation output directory exists
out_dir = os.path.dirname(ANNOTATIONS_OUT)
if out_dir.strip() != "":
    os.makedirs(out_dir, exist_ok=True)

# Ensure frames root exists
os.makedirs(OUTPUT_FRAMES_ROOT, exist_ok=True)


# ============================================================
# UTILS
# ============================================================

def extract_basename(path: str) -> str:
    base = ntpath.basename(path)
    if not base:
        base = os.path.basename(path)
    return base


def extract_video_id_from_video_path(video_path: str) -> str:
    base = extract_basename(video_path)
    vid, _ = os.path.splitext(base)
    return vid


def save_annotations_safe(annotations, path):
    """
    Save annotations atomically: write to temp file, then replace.
    """
    out_dir = os.path.dirname(path)
    if out_dir.strip() != "":
        os.makedirs(out_dir, exist_ok=True)

    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(annotations, f, indent=2)
    os.replace(tmp_path, path)
    print(f"[INFO] Saved annotations to {path}", flush=True)

def load_and_merge_annotations():
    """
    Load base annotations from ANNOTATIONS_IN.
    If ANNOTATIONS_OUT exists, merge to support resume:
      - Always propagate patient info (and all non-frame fields) from base -> merged output
      - If output already has frames for a video, keep frames and DO NOT reprocess
    """
    with open(ANNOTATIONS_IN, "r") as f:
        base_annotations = json.load(f)

    if not os.path.exists(ANNOTATIONS_OUT):
        print("[INFO] No existing output JSON found, starting fresh.", flush=True)
        return base_annotations

    print(f"[INFO] Found existing {ANNOTATIONS_OUT}, merging to resume...", flush=True)
    with open(ANNOTATIONS_OUT, "r") as f:
        existing_annotations = json.load(f)

    # Map existing by video_path
    existing_by_vpath = {}
    for e in existing_annotations:
        vp = e.get("video_path")
        if vp:
            existing_by_vpath[vp] = e

    merged = []
    reused = 0
    updated_patient = 0

    for base in base_annotations:
        vp = base.get("video_path")
        ex = existing_by_vpath.get(vp)

        if ex and ex.get("frames"):
            # Keep frames from existing, but refresh ALL other fields from base
            merged_entry = dict(ex)  # start from existing (keeps frames + any extra computed fields)
            old_frames = merged_entry.get("frames")

            for k, v in base.items():
                if k == "frames":
                    continue
                merged_entry[k] = v

            merged_entry["frames"] = old_frames
            merged.append(merged_entry)
            reused += 1

            # (optional) count if patient info exists in base
            if "patient" in base or "patient_info" in base:
                updated_patient += 1
        else:
            merged.append(base)

    print(f"[INFO] Merged annotations. Reused {reused} processed videos (kept frames).", flush=True)
    if updated_patient > 0:
        print(f"[INFO] Updated patient fields for {updated_patient} reused videos.", flush=True)

    return merged

# ============================================================
# Eardrum model
# ============================================================

import net.resnet50_cam


def load_eardrum_model():
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    model = net.resnet50_cam.Net(out_dim=2)
    state = torch.load(MODEL_WEIGHTS, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    return model, transform, device


def compute_eardrum_score_from_frame(frame_bgr, model, transform, device):
    # Note: Frame is BGR coming in, we convert to RGB for PIL
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)
    tensor = transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        score = probs[0, 1].item()

    return score


# ============================================================
# QUALITY & BLUR
# ============================================================

def generate_mask_from_frame(frame_bgr):
    img = frame_bgr
    if img is None:
        return None, None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    scale = 224.0 / max(h, w)
    resized_h, resized_w = int(h * scale), int(w * scale)
    gray_resized = cv2.resize(gray, (resized_w, resized_h))

    gray_eq = exposure.equalize_adapthist(gray_resized / 255.0) * 255
    gray_eq = gray_eq.astype(np.uint8)
    blurred = cv2.medianBlur(gray_eq, 5)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=20,
        param1=70,
        param2=30,
        minRadius=40,
        maxRadius=int(max(resized_h, resized_w) * 0.5),
    )

    best_score = -np.inf
    best_circle = None
    Y, X = np.ogrid[:resized_h, :resized_w]

    if circles is not None:
        for c in np.uint16(np.around(circles[0])):
            cx, cy, r = c
            if abs(cx - resized_w // 2) > 40 or abs(cy - resized_h // 2) > 20:
                continue
            mask_in = (X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2
            mask_out = ((X - cx) ** 2 + (Y - cy) ** 2 <= (r + 12) ** 2) & (~mask_in)

            if mask_in.sum() < 100:
                continue

            mean_in = gray_resized[mask_in].mean()
            mean_out = gray_resized[mask_out].mean()
            score = mean_in - mean_out
            if score > best_score:
                best_score = score
                best_circle = (cx, cy, r)

    mask_circle = np.zeros((resized_h, resized_w), dtype=bool)
    if best_circle is not None:
        cx, cy, r = best_circle
        mask_circle = (X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2
    else:
        cx, cy = resized_w // 2, resized_h // 2
        r = int(min(resized_h, resized_w) * 0.45)
        mask_circle = (X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2

    mask_full = cv2.resize(
        mask_circle.astype(np.uint8),
        (w, h),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)

    gray_eq_fullres = exposure.equalize_adapthist(gray / 255.0) * 255
    gray_eq_fullres = gray_eq_fullres.astype(np.uint8)

    _, bright_mask = cv2.threshold(gray_eq_fullres, 200, 255, cv2.THRESH_BINARY)
    bright_mask = bright_mask > 0
    _, dark_mask = cv2.threshold(gray_eq_fullres, 30, 255, cv2.THRESH_BINARY_INV)
    dark_mask = dark_mask > 0

    remove_mask = bright_mask | dark_mask
    final_mask = mask_full & (~remove_mask)

    kernel = np.ones((19, 19), np.uint8)
    final_mask = cv2.erode(final_mask.astype(np.uint8), kernel, iterations=1)

    if best_circle is not None:
        scale_inv = max(h, w) / 224.0
        cx_full = int(best_circle[0] * scale_inv)
        cy_full = int(best_circle[1] * scale_inv)
        r_full = int(best_circle[2] * scale_inv)
        best_circle_full = (cx_full, cy_full, r_full)
    else:
        best_circle_full = (w // 2, h // 2, int(min(h, w) * 0.45))

    return final_mask.astype(np.uint8), gray, best_circle_full


def compute_image_quality_from_frame(frame_bgr, mask):
    mask_bool = mask.astype(bool)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray_masked = gray[mask_bool]

    if gray_masked.size == 0:
        return dict(
            brightness=-1,
            sharpness=-1,
            local_std=-1,
            colorfulness=-1,
        )

    brightness = float(np.mean(gray_masked))

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(np.var(laplacian[mask_bool]))

    local_std = cv2.GaussianBlur(gray.astype(np.float32) ** 2, (3, 3), 0)
    local_std = np.sqrt(
        local_std - cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0) ** 2
    )
    local_std_mean = float(np.mean(local_std[mask_bool]))

    # NOTE: This assumes frame_bgr is BGR (0=B, 1=G, 2=R)
    R, G, B = frame_bgr[:, :, 2], frame_bgr[:, :, 1], frame_bgr[:, :, 0]
    rg = np.abs(R - G)
    yb = np.abs(0.5 * (R + G) - B)
    colorfulness = np.sqrt(
        np.var(rg[mask_bool]) + np.var(yb[mask_bool])
    ) + 0.3 * np.sqrt(
        np.mean(rg[mask_bool]) ** 2 + np.mean(yb[mask_bool]) ** 2
    )

    return dict(
        brightness=brightness,
        sharpness=sharpness,
        local_std=local_std_mean,
        colorfulness=float(colorfulness),
    )


def compute_gradient_hist_span(patch_gray, mask, tau=25.0):
    gx = cv2.Sobel(patch_gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch_gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)

    valid_pixels = mask == 1
    grad_mag_masked = grad_mag[valid_pixels].reshape(-1, 1)
    if grad_mag_masked.size == 0:
        return 0.0

    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=0)
    gmm.fit(grad_mag_masked)
    variances = [gmm.covariances_[i][0, 0] for i in range(2)]
    sigma1 = max(variances)

    patch_gray = np.clip(patch_gray, 0, 255).astype(np.float32)
    patch_gray = np.nan_to_num(patch_gray, nan=0.0, posinf=255.0, neginf=0.0)
    patch_gray_masked = patch_gray[valid_pixels]
    Lmax = np.max(patch_gray_masked)
    Lmin = np.min(patch_gray_masked)
    C_p = (Lmax - Lmin) / (Lmax + Lmin + EPS)

    q2 = (tau * sigma1) / (C_p + EPS)
    return float(q2)


def compute_blur_score(gray, mask, circle, tau=25.0):
    coverage = np.sum(mask) / (mask.size + EPS)
    if coverage < 0.1:
        return 0.0
    q2 = compute_gradient_hist_span(gray, mask, tau=tau)
    blur_score = q2
    return float(blur_score)


def compute_quality_and_blur_from_frame(frame_bgr):
    mask, gray, circle = generate_mask_from_frame(frame_bgr)
    if mask is None or gray is None or circle is None:
        return dict(
            brightness=-1,
            sharpness=-1,
            local_std=-1,
            colorfulness=-1,
            blurriness=-1,
        )

    q = compute_image_quality_from_frame(frame_bgr, mask)
    blur = compute_blur_score(gray, mask, circle)
    q["blurriness"] = blur
    return q


# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    print("[INFO] Starting compute_frame_scores_from_videos.py", flush=True)

    # Load and merge annotations (for resume)
    annotations = load_and_merge_annotations()

    # >>> 关键：merge完立刻保存一次，确保新字段写回磁盘
    save_annotations_safe(annotations, ANNOTATIONS_OUT)

    # Eardrum model
    print("[INFO] Loading eardrum model...", flush=True)
    model, transform, device = load_eardrum_model()
    print("[INFO] Eardrum model loaded.", flush=True)

    # Logistic regression model for quality
    print("[INFO] Loading logistic regression model...", flush=True)
    try:
        lr_model = joblib.load(LOGISTIC_MODEL_PATH)
        print("[INFO] Logistic regression model loaded.", flush=True)
    except FileNotFoundError:
        lr_model = None
        print(f"[WARN] Logistic model '{LOGISTIC_MODEL_PATH}' not found. quality_score will be -1.", flush=True)

    processed_videos = 0
    skipped_videos = 0

    for idx, entry in enumerate(annotations):
        video_path = entry.get("video_path", "")

        # Skip if already processed (frames exist and non-empty)
        if entry.get("frames"):
            skipped_videos += 1
            print(f"[SKIP] ({idx}) Already has frames: {video_path}", flush=True)
            continue

        if not video_path or not os.path.exists(video_path):
            print(f"[WARN] ({idx}) Video path missing or not found: {video_path}", flush=True)
            continue

        video_id = extract_video_id_from_video_path(video_path)
        out_dir = os.path.join(OUTPUT_FRAMES_ROOT, video_id)
        os.makedirs(out_dir, exist_ok=True)

        frames_info = []

        print(f"[INFO] ({idx}) Processing video_ID={video_id}, path={video_path}", flush=True)

        try:
            reader = imageio.get_reader(video_path)
        except Exception as e:
            print(f"[WARN] ({idx}) Failed to open video with imageio: {video_path} Error: {e}", flush=True)
            continue
        
        for frame_idx, frame_rgb in enumerate(reader):
            if frame_rgb is None:
                continue
            
            frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            try:
                eardrum_score = compute_eardrum_score_from_frame(
                    frame, model, transform, device
                )
            except Exception as e:
                print(f"[ERR] Eardrum score failed (video={video_id}, frame={frame_idx}): {e}", flush=True)
                eardrum_score = -1.0

            try:
                qdict = compute_quality_and_blur_from_frame(frame)
            except Exception as e:
                print(f"[ERR] Quality/blur failed (video={video_id}, frame={frame_idx}): {e}", flush=True)
                qdict = dict(
                    brightness=-1,
                    sharpness=-1,
                    local_std=-1,
                    colorfulness=-1,
                    blurriness=-1,
                )

            if lr_model is not None:
                feats = [
                    qdict.get("colorfulness", -1),
                    qdict.get("local_std", -1),
                    qdict.get("sharpness", -1),
                    qdict.get("brightness", -1),
                ]
                if any(f is None for f in feats) or any(f == -1 for f in feats):
                    quality_score = -1.0
                else:
                    try:
                        X = np.array(feats, dtype=float).reshape(1, -1)
                        quality_score = float(lr_model.predict_proba(X)[0, 1])
                    except Exception as e:
                        print(f"[ERR] Quality LR failed (video={video_id}, frame={frame_idx}): {e}", flush=True)
                        quality_score = -1.0
            else:
                quality_score = -1.0

            img_name = f"{frame_idx:06d}.png"
            out_img_path = os.path.join(out_dir, img_name)
            try:
                pil_img = Image.fromarray(frame_rgb)
                pil_resized = pil_img.resize((224, 224), Image.BILINEAR)
                pil_resized.save(out_img_path)
            except Exception as e:
                print(f"[ERR] Saving resized frame failed (video={video_id}, frame={frame_idx}): {e}", flush=True)
                out_img_path = ""

            frames_info.append(
                {
                    "frame_index": frame_idx,
                    "img": img_name,
                    "img_path": out_img_path,
                    "eardrum_score": eardrum_score,
                    "brightness": qdict.get("brightness", -1),
                    "sharpness": qdict.get("sharpness", -1),
                    "local_std": qdict.get("local_std", -1),
                    "colorfulness": qdict.get("colorfulness", -1),
                    "blurriness": qdict.get("blurriness", -1),
                    "quality_score": quality_score,
                }
            )

        reader.close()
        
        entry["frames"] = frames_info
        processed_videos += 1

        print(f"[INFO] Finished video_ID={video_id}: {len(frames_info)} frames saved to {out_dir}", flush=True)

        save_annotations_safe(annotations, ANNOTATIONS_OUT)

    # >>> 再加一个最终保存，更稳
    save_annotations_safe(annotations, ANNOTATIONS_OUT)

    print(f"[SUMMARY] Processed videos: {processed_videos}, Skipped already-processed: {skipped_videos}", flush=True)
    print(f"[SUMMARY] Final annotations saved to {ANNOTATIONS_OUT}", flush=True)

# def main():
#     print("[INFO] Starting compute_frame_scores_from_videos.py", flush=True)

#     # Load and merge annotations (for resume)
#     annotations = load_and_merge_annotations()

#     # Eardrum model
#     print("[INFO] Loading eardrum model...", flush=True)
#     model, transform, device = load_eardrum_model()
#     print("[INFO] Eardrum model loaded.", flush=True)

#     # Logistic regression model for quality
#     print("[INFO] Loading logistic regression model...", flush=True)
#     try:
#         lr_model = joblib.load(LOGISTIC_MODEL_PATH)
#         print("[INFO] Logistic regression model loaded.", flush=True)
#     except FileNotFoundError:
#         lr_model = None
#         print(f"[WARN] Logistic model '{LOGISTIC_MODEL_PATH}' not found. quality_score will be -1.", flush=True)

#     processed_videos = 0
#     skipped_videos = 0

#     for idx, entry in enumerate(annotations):
#         video_path = entry.get("video_path", "")

#         # Skip if already processed (frames exist and non-empty)
#         if entry.get("frames"):
#             skipped_videos += 1
#             print(f"[SKIP] ({idx}) Already has frames: {video_path}", flush=True)
#             continue

#         if not video_path or not os.path.exists(video_path):
#             print(f"[WARN] ({idx}) Video path missing or not found: {video_path}", flush=True)
#             continue

#         video_id = extract_video_id_from_video_path(video_path)
#         out_dir = os.path.join(OUTPUT_FRAMES_ROOT, video_id)
#         os.makedirs(out_dir, exist_ok=True)

#         frames_info = []

#         print(f"[INFO] ({idx}) Processing video_ID={video_id}, path={video_path}", flush=True)

#         # --------------------------------------------------------
#         # REPLACED CV2 WITH IMAGEIO
#         # --------------------------------------------------------
#         try:
#             reader = imageio.get_reader(video_path)
#         except Exception as e:
#             print(f"[WARN] ({idx}) Failed to open video with imageio: {video_path} Error: {e}", flush=True)
#             continue
        
#         # Iterate using enumerate (cleaner for imageio)
#         for frame_idx, frame_rgb in enumerate(reader):
#             if frame_rgb is None:
#                 continue
            
#             # --- CRITICAL ---
#             # imageio reads as RGB. Your helper functions (OpenCV based) expect BGR.
#             # We must convert here, otherwise 'colorfulness' and other metrics will be wrong.
#             frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

#             # 1) Eardrum score
#             try:
#                 eardrum_score = compute_eardrum_score_from_frame(
#                     frame, model, transform, device
#                 )
#             except Exception as e:
#                 print(f"[ERR] Eardrum score failed (video={video_id}, frame={frame_idx}): {e}", flush=True)
#                 eardrum_score = -1.0

#             # 2) Quality + blur
#             try:
#                 qdict = compute_quality_and_blur_from_frame(frame)
#             except Exception as e:
#                 print(f"[ERR] Quality/blur failed (video={video_id}, frame={frame_idx}): {e}", flush=True)
#                 qdict = dict(
#                     brightness=-1,
#                     sharpness=-1,
#                     local_std=-1,
#                     colorfulness=-1,
#                     blurriness=-1,
#                 )

#             # 3) Quality score via logistic regression
#             if lr_model is not None:
#                 feats = [
#                     qdict.get("colorfulness", -1),
#                     qdict.get("local_std", -1),
#                     qdict.get("sharpness", -1),
#                     qdict.get("brightness", -1),
#                 ]
#                 if any(f is None for f in feats) or any(f == -1 for f in feats):
#                     quality_score = -1.0
#                 else:
#                     try:
#                         X = np.array(feats, dtype=float).reshape(1, -1)
#                         quality_score = float(lr_model.predict_proba(X)[0, 1])
#                     except Exception as e:
#                         print(f"[ERR] Quality LR failed (video={video_id}, frame={frame_idx}): {e}", flush=True)
#                         quality_score = -1.0
#             else:
#                 quality_score = -1.0

#             # 4) Save 224x224 PNG
#             img_name = f"{frame_idx:06d}.png"
#             out_img_path = os.path.join(out_dir, img_name)
#             try:
#                 # Convert BGR back to RGB for PIL, or just use the original frame_rgb from imageio
#                 # We use frame_rgb directly here since it is already RGB suitable for PIL
#                 pil_img = Image.fromarray(frame_rgb)
#                 pil_resized = pil_img.resize((224, 224), Image.BILINEAR)
#                 pil_resized.save(out_img_path)
#             except Exception as e:
#                 print(f"[ERR] Saving resized frame failed (video={video_id}, frame={frame_idx}): {e}", flush=True)
#                 out_img_path = ""

#             frames_info.append(
#                 {
#                     "frame_index": frame_idx,
#                     "img": img_name,
#                     "img_path": out_img_path,
#                     "eardrum_score": eardrum_score,
#                     "brightness": qdict.get("brightness", -1),
#                     "sharpness": qdict.get("sharpness", -1),
#                     "local_std": qdict.get("local_std", -1),
#                     "colorfulness": qdict.get("colorfulness", -1),
#                     "blurriness": qdict.get("blurriness", -1),
#                     "quality_score": quality_score,
#                 }
#             )

#         # Close the reader
#         reader.close()
        
#         entry["frames"] = frames_info
#         processed_videos += 1

#         print(f"[INFO] Finished video_ID={video_id}: {len(frames_info)} frames saved to {out_dir}", flush=True)

#         # Save after each video so we can resume safely
#         save_annotations_safe(annotations, ANNOTATIONS_OUT)

#     print(f"[SUMMARY] Processed videos: {processed_videos}, Skipped already-processed: {skipped_videos}", flush=True)
#     print(f"[SUMMARY] Final annotations saved to {ANNOTATIONS_OUT}", flush=True)


if __name__ == "__main__":
    main()
# %%

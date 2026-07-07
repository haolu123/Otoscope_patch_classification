#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Update otoscope annotation JSON using Dr. Moberly review_results.xlsx,
with strict label normalization using GROUP_KEYWORDS.

Your review sheet columns:
Video Name | Original D1 | Review D1 Agreement | Final D1 Diagnosis | Alternate D1 Input |
Original D2 | Review D2 Agreement | Final D2 Diagnosis | Alternate D2 Input |
... (optional columns like For Training)

Core requirements:
1) If Moberly agrees -> keep original label (for that Dx)
2) If Moberly disagrees -> use Moberly final diagnosis (normalized)
3) If Moberly says cannot tell / unable to visualize -> remove that video
4) If Moberly final diagnosis cannot be mapped to GROUP_KEYWORDS -> remove that video
5) Special: Review D2 Agreement == N/A means no second abnormal (Final D2 should be Normal).
"""

import os
import re
import json
import glob
import argparse
from typing import Dict, List, Tuple, Optional

import pandas as pd


# -------------------------
# Your normalization dictionary
# -------------------------
GROUP_KEYWORDS = {
    "normal": [
        "normal", "nornal",
        "within normal limits",
        "clear"
    ],
    "effusion": [
        "effusion","mucoid effusion","purulent effusion",
        "serous effusion", "aompurulent effusion",
        "mucopurulent effusion", "scant mucoid effusion",
        "mucoid effsuuon", "mucioid effusion", "clear effusion",
        "mucoud effusion",
        "mucoid"
    ],
    "aom": [
        "aom","left aom", "bilateral aom", "right aom",
        "acute otitis media", "right aom with drainage",
        "right aom influenza a", "left aom with cerumen",
        "slight erythemano aom", "right recurrent aom",
        "erythema",
        "resolving aom",
        "early aom"
    ],
    "perforation": [
        "perforation","double perforation",
        "draining perforation", "ruptured", "hole",
        "small hole",
        "ruptured tm"
    ],
    "tube": [
        "tube", "ear tube", "tm tube", "tm tubes",
        "tube left ear tube drainage", "tube in ear canal",
        "tm normal tube out in canal",
        "tympanostomy tube"
    ],
    "cerumen": [
        "cerumen", "wax","some wax present","right cerumen",
        "left ear cerumen","oc", "noc",
        "partial cerumen obstruction"
    ],
    "cholesteatoma": [
        "cholesteatoma",
        "cholestatoma",
        "ear canal cholesteatoma"
    ],
    "tympanosclerosis": [
        "tympanosclerosis", "myringosclerosis", "myringiosclerosis", "typpanosclerosis"
    ],
    "otorrhea": [
        "otorrhea", "ottorhea", "drainage", "sanguinous", "ottohrea", "sanguinous otorrhea",
        "bleeding",
        "blood"
    ],
    "granuloma": [
        "granuloma", "granulation", "noc or granuloma",
        "granulation tissue"
    ],
    "myringitis": ["myringitis", "bullous"],
    "retraction": ["retraction", "retracted", "recttraction", "retraction pocket", "rectraction"],
    "thickened": ["thickened", "thickened membrane", "thickened tympanic membrane"],
    "foreign body": ["foreign body"],
    "ear canal mass": [
        "mass", "middle ear mass", "ear canal mass", "osteoma", "fibrosis",
        "ear canal fibrosis",
        "encephalocele"
    ],
    "otoscopy artifact": [
        "prosthesis",
        "drop residue",
        "dried drops",
        "residue",
        "water in ear"
    ],
    "exostoses": ["exostoses", "exostosies"],
    "otitis externa": [
        "otitis externa", "acute otitis externa",
        "oe"
    ],
    "post surgical": [
        "ps",
        "postsurgical",
        "cartilage graft"
    ],
    "cartilage": ["cartilage"]
}

# Pre-build reverse lookup for fast mapping
# We map cleaned keyword -> group
def _build_keyword_to_group(group_keywords: Dict[str, List[str]]) -> Dict[str, str]:
    m = {}
    for group, kws in group_keywords.items():
        for kw in kws:
            m[clean_text(kw)] = group
    return m


# -------------------------
# Text / label utilities
# -------------------------
def clean_text(x) -> str:
    """Lower + strip + remove parentheses content + keep alnum/space."""
    if x is None or (isinstance(x, float) and pd.isna(x)) or pd.isna(x):
        return ""
    s = str(x).strip().lower()
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"[^a-z0-9\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


DROP_PHRASES = [
    "cannot tell",
    "cant tell",
    "can not tell",
    "unable to visualize",
    "unable to visualise",
    "unable to see",
    "unclear",
    "not sure",
]

def is_drop_text(x) -> bool:
    s = clean_text(x)
    if not s:
        return False
    return any(p in s for p in DROP_PHRASES)


def parse_agreement(x) -> str:
    """
    Normalize:
      Agree -> agree
      Disagree -> disagree
      N/A -> na
      else -> unknown
    """
    s = ("" if x is None else str(x)).strip().lower()
    if not s:
        return "unknown"
    if s in ["n/a", "na"]:
        return "na"
    if "agree" in s:
        return "agree"
    if "disagree" in s:
        return "disagree"
    return "unknown"


def stem_from_any_path_or_name(x: str) -> str:
    """'/path/CE1115L.avi' or 'CE1115L.avi' -> 'CE1115L'"""
    if x is None:
        return ""
    s = str(x).strip()
    s = os.path.basename(s)
    s = os.path.splitext(s)[0]
    s = s.replace(" ", "")
    return s


def is_new_video_row(original_d1: str) -> bool:
    return (original_d1 or "").strip().lower() == "n/a (new video)"


def map_to_group_or_none(raw_diag: str, keyword_to_group: Dict[str, str]) -> Optional[str]:
    """
    Strict mapping:
      - clean the diagnosis text
      - if it matches any keyword exactly -> return its group label
      - else return None (meaning "not in dict" -> remove video)
    """
    s = clean_text(raw_diag)
    if not s:
        return None

    # Some sheets might include extra spaces; we already normalized them.
    # Strict exact-match to your keywords:
    if s in keyword_to_group:
        group = keyword_to_group[s]
        # If group is 'normal', we represent as empty string in JSON labels:
        return "" if group == "normal" else group

    return None


# -------------------------
# Load reviews
# -------------------------
def load_reviews(reviews_root: str) -> pd.DataFrame:
    pattern = os.path.join(reviews_root, "NCH Data*", "review_results.xlsx")
    files = glob.glob(pattern)

    if not files:
        files = glob.glob(os.path.join(reviews_root, "**", "review_results.xlsx"), recursive=True)

    if not files:
        raise FileNotFoundError(f"No review_results.xlsx found under: {reviews_root}")

    dfs = []
    for f in sorted(files):
        df = pd.read_excel(f)
        df.columns = [c.strip() for c in df.columns]
        df["__source_file__"] = f
        df["__source_folder__"] = os.path.basename(os.path.dirname(f))
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


# -------------------------
# Update logic
# -------------------------
def update_json_with_moberly_reviews(
    annotations: List[dict],
    reviews_df: pd.DataFrame,
    only_for_training: bool = False,
    enforce_d2_na_clear: bool = False,
) -> Tuple[List[dict], pd.DataFrame]:

    required_cols = [
        "Video Name",
        "Original D1",
        "Review D1 Agreement",
        "Final D1 Diagnosis",
        "Original D2",
        "Review D2 Agreement",
        "Final D2 Diagnosis",
    ]
    for c in required_cols:
        if c not in reviews_df.columns:
            raise ValueError(f"Missing required column in review sheet: '{c}'")

    keyword_to_group = _build_keyword_to_group(GROUP_KEYWORDS)

    # Build JSON lookup
    by_id: Dict[str, dict] = {}
    by_stem: Dict[str, dict] = {}
    for a in annotations:
        vid = str(a.get("video_ID", "")).strip()
        if vid:
            by_id[vid] = a
        st = stem_from_any_path_or_name(a.get("video_path", ""))
        if st:
            by_stem[st] = a

    # Optional filter For Training == Yes
    if only_for_training and "For Training" in reviews_df.columns:
        ft = reviews_df["For Training"].astype(str).str.strip().str.lower()
        reviews_iter = reviews_df[ft == "yes"].copy()
    else:
        reviews_iter = reviews_df

    logs = []
    removed_ids = set()

    for _, row in reviews_iter.iterrows():
        video_name = row.get("Video Name", "")
        key = stem_from_any_path_or_name(video_name)
        if not key:
            continue

        # ignore new video rows
        if is_new_video_row(str(row.get("Original D1", "")).strip()):
            logs.append({
                "video_key": key,
                "action": "ignore_new_video_row",
                "reason": "Original D1 is N/A (NEW VIDEO)",
                "video_name": video_name,
                "source_file": row.get("__source_file__", ""),
                "source_folder": row.get("__source_folder__", ""),
            })
            continue

        ann = by_id.get(key) or by_stem.get(key)
        if ann is None:
            logs.append({
                "video_key": key,
                "action": "review_not_matched_in_json",
                "video_name": video_name,
                "source_file": row.get("__source_file__", ""),
                "source_folder": row.get("__source_folder__", ""),
            })
            continue

        vid = ann.get("video_ID", "")
        if vid in removed_ids:
            continue

        old1, old2, old3 = ann.get("label1", ""), ann.get("label2", ""), ann.get("label3", "")

        a1 = parse_agreement(row.get("Review D1 Agreement", ""))
        a2 = parse_agreement(row.get("Review D2 Agreement", ""))

        # choose final diagnosis text (fallback to alternate)
        d1_final = row.get("Final D1 Diagnosis", "")
        d2_final = row.get("Final D2 Diagnosis", "")
        d1_alt = row.get("Alternate D1 Input", "") if "Alternate D1 Input" in reviews_df.columns else ""
        d2_alt = row.get("Alternate D2 Input", "") if "Alternate D2 Input" in reviews_df.columns else ""

        d1_text = d1_final if str(d1_final).strip() else d1_alt
        d2_text = d2_final if str(d2_final).strip() else d2_alt

        # Drop if cannot tell/unable to visualize appears in final diagnosis text
        if is_drop_text(d1_text) or is_drop_text(d2_text):
            removed_ids.add(vid)
            logs.append({
                "video_key": key,
                "video_ID": vid,
                "action": "remove",
                "reason": "cannot_tell_or_unable_to_visualize",
                "agree_d1": a1,
                "agree_d2": a2,
                "old_label1": old1, "old_label2": old2, "old_label3": old3,
                "final_d1_text": str(d1_text), "final_d2_text": str(d2_text),
                "source_file": row.get("__source_file__", ""),
                "source_folder": row.get("__source_folder__", ""),
            })
            continue

        # Strict mapping to your dictionary: if mapping fails -> remove video
        mapped_d1 = map_to_group_or_none(d1_text, keyword_to_group)
        mapped_d2 = map_to_group_or_none(d2_text, keyword_to_group)

        # Special handling: Review D2 Agreement == N/A means no second abnormal,
        # and Final D2 Diagnosis should be Normal; we allow mapped_d2 == "".
        # If D2 is N/A but mapping returned None, still remove (means weird text).
        if mapped_d1 is None:
            removed_ids.add(vid)
            logs.append({
                "video_key": key,
                "video_ID": vid,
                "action": "remove",
                "reason": "final_d1_not_in_dict",
                "agree_d1": a1, "agree_d2": a2,
                "old_label1": old1, "old_label2": old2, "old_label3": old3,
                "final_d1_text": str(d1_text),
                "source_file": row.get("__source_file__", ""),
                "source_folder": row.get("__source_folder__", ""),
            })
            continue

        if mapped_d2 is None:
            removed_ids.add(vid)
            logs.append({
                "video_key": key,
                "video_ID": vid,
                "action": "remove",
                "reason": "final_d2_not_in_dict",
                "agree_d1": a1, "agree_d2": a2,
                "old_label1": old1, "old_label2": old2, "old_label3": old3,
                "final_d2_text": str(d2_text),
                "source_file": row.get("__source_file__", ""),
                "source_folder": row.get("__source_folder__", ""),
            })
            continue

        # Apply updates per agreement
        new1, new2, new3 = old1, old2, old3
        changed_d1 = False
        changed_d2 = False

        # D1
        if a1 == "disagree":
            new1 = mapped_d1
            changed_d1 = (new1 != old1)

        # D2
        if a2 == "disagree":
            new2 = mapped_d2
            changed_d2 = (new2 != old2)
        elif a2 == "na":
            # means no second abnormal (normal)
            if enforce_d2_na_clear:
                if old2 != "":
                    new2 = ""
                    changed_d2 = True
            # else keep old2

        # Write back or keep
        if changed_d1 or changed_d2:
            ann["label1"], ann["label2"], ann["label3"] = new1, new2, new3
            action = "overwrite_both" if (changed_d1 and changed_d2) else ("overwrite_d1" if changed_d1 else "overwrite_d2")
            logs.append({
                "video_key": key,
                "video_ID": vid,
                "action": action,
                "agree_d1": a1, "agree_d2": a2,
                "old_label1": old1, "old_label2": old2, "old_label3": old3,
                "new_label1": new1, "new_label2": new2, "new_label3": new3,
                "final_d1_text": str(d1_text), "final_d2_text": str(d2_text),
                "mapped_d1": mapped_d1, "mapped_d2": mapped_d2,
                "source_file": row.get("__source_file__", ""),
                "source_folder": row.get("__source_folder__", ""),
            })
        else:
            logs.append({
                "video_key": key,
                "video_ID": vid,
                "action": "keep",
                "agree_d1": a1, "agree_d2": a2,
                "old_label1": old1, "old_label2": old2, "old_label3": old3,
                "final_d1_text": str(d1_text), "final_d2_text": str(d2_text),
                "mapped_d1": mapped_d1, "mapped_d2": mapped_d2,
                "source_file": row.get("__source_file__", ""),
                "source_folder": row.get("__source_folder__", ""),
            })

    updated = [a for a in annotations if a.get("video_ID", "") not in removed_ids]
    return updated, pd.DataFrame(logs)


# -------------------------
# CLI
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_json", required=True, help="Original annotations JSON (in current folder is OK).")
    ap.add_argument("--reviews_root", required=True, help="Root folder containing review_results.xlsx files.")
    ap.add_argument("--output_json", required=True, help="Output updated JSON.")
    ap.add_argument("--log_csv", required=True, help="CSV log file of changes/removals.")
    ap.add_argument("--only_for_training", action="store_true",
                    help="Only use review rows where 'For Training' == Yes (if column exists).")
    ap.add_argument("--enforce_d2_na_clear", action="store_true",
                    help="If Review D2 Agreement == N/A, force label2='' (clear secondary label).")
    args = ap.parse_args()

    with open(args.input_json, "r") as f:
        annotations = json.load(f)

    reviews_df = load_reviews(args.reviews_root)

    updated, log_df = update_json_with_moberly_reviews(
        annotations=annotations,
        reviews_df=reviews_df,
        only_for_training=args.only_for_training,
        enforce_d2_na_clear=args.enforce_d2_na_clear,
    )

    with open(args.output_json, "w") as f:
        json.dump(updated, f, indent=2)

    log_df.to_csv(args.log_csv, index=False)

    print("✅ Done")
    print(f"  Input videos:  {len(annotations)}")
    print(f"  Output videos: {len(updated)}")
    if not log_df.empty and "action" in log_df.columns:
        print("  Actions summary:")
        print(log_df["action"].value_counts().to_string())


if __name__ == "__main__":
    main()
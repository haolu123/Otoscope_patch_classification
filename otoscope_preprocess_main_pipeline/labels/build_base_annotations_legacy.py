# %%
import os
import re
import json
import csv
from collections import defaultdict
import pandas as pd

# ======================
# Config
# ======================

# Stable / historic datasets
EXCEL_2019_2021 = "/isilon/datalake/gurcan_rsch/original/otoscope/Autoscope/otoscope_videos/Gabriella_ReCategorized_Label/Re-Categorized Data 2019-2021.xlsx"
VIDEO_2019_2021_ROOT = "/isilon/datalake/gurcan_rsch/original/otoscope/Autoscope/otoscope_videos/2019_2021"

EXCEL_2023_2024 = "/isilon/datalake/gurcan_rsch/original/otoscope/Autoscope/otoscope_videos/2023_2024/Data collection form Prospective_video_collection 10.8.24.xlsx"
VIDEO_2023_2024_ROOT = "/isilon/datalake/gurcan_rsch/original/otoscope/Autoscope/otoscope_videos/2023_2024"

# Continuously updated dataset
BASE_2024_2025_ROOT = "/isilon/datalake/gurcan_rsch/original/otoscope/Autoscope/otoscope_videos/2024_2025"

VALID_SHEETS = ["Iyer", "Maki", "Elmaraghy", "dataset"]
VALID_EXTS = [".mov", ".MOV", ".avi"]  # normalize to lower in code

OUTPUT_UPDATED_JSON = "updated_annotations.json"
OUTPUT_UNMATCHED_CSV = "unmatched_labels.csv"

# ======================
# Label cleaning & mapping
# ======================

def clean_label(label):
    """Standardize label text: strip (), remove special chars, trim."""
    if pd.isna(label):
        return ""
    label = str(label)
    label = re.sub(r"\(.*?\)", "", label)          # remove things in parentheses
    label = re.sub(r"[^a-zA-Z0-9\s]", "", label)   # keep alnum + space
    return label.strip()

# Group-level mapping keywords
GROUP_KEYWORDS = {
    "normal": [
        "normal", "nornal",
        "within normal limits",  # 对应 label: within normal limits
        "clear"                  # 对应 label: clear
        ],
    "effusion": [
        "effusion","mucoid effusion","purulent effusion", 
        "serous effusion", 'aompurulent effusion', 
        'mucopurulent effusion', 'scant mucoid effusion', 
        'mucoid effsuuon', 'mucioid effusion', 'clear effusion',
        "mucoud effusion",       # [新增] 修正拼写错误 (CE1150L)
        "mucoid"                 # [新增] 简写 (CE192R)
        ],
    "aom": [
        "aom",'left aom', 'bilateral aom', 'right aom', 
        "acute otitis media", "right aom with drainage", 
        'right aom influenza a', "left aom with cerumen",
        'slight erythemano aom', 'right recurrent aom',
        "erythema",              # [新增] AOM的主要特征 (MI91L, MI80R)
        "resolving aom",         # [新增] AOM恢复期 (   )
        "early aom"              # [新增] 早期AOM (MI110R)
        ],
    "perforation": [
        "perforation",'double perforation',
        'draining perforation', "ruptured", "hole",
        "small hole",            # [新增] 同义词 (CE193R)
        "ruptured tm"            # [新增] 同义词 (MI31R)
        ],
    "tube": [
        "tube", "ear tube", "tm tube", 'tm tubes', 
        'tube left ear tube drainage', 'tube in ear canal', 
        'tm normal tube out in canal',
        "tympanostomy tube"      # [新增] 专业术语 (CE1272R)
        ],
    "cerumen": [
        "cerumen", "wax",'some wax present','right cerumen', 
        'left ear cerumen','oc', "noc",
        "partial cerumen obstruction" # [新增] 描述性语句 (CE1272R)
        ], # Non-obstructing cerumen (NOC), Obstructing Cerumen (OC)
    "cholesteatoma": [
        "cholesteatoma",
        "cholestatoma",          # [新增] 常见拼写错误 (AM1189R)
        "ear canal cholesteatoma" # [新增] 位置描述 (AM1106L)
        ],
    "tympanosclerosis": [
        "tympanosclerosis", "myringosclerosis", "myringiosclerosis", "typpanosclerosis"
        ],
    "otorrhea": [
        "otorrhea", "ottorhea", "drainage", "sanguinous",'ottohrea', 'sanguinous otorrhea'
        "bleeding",              # [新增] 对应 label: bleeding
        "blood"                  # [新增] 对应 label: ruptured tm blood / blood on tm
        ],
    "granuloma": [
        "granuloma", "granulation", 'noc or granuloma',
        "granulation tissue"     # [新增] 完整术语 (CE1030R)
        ],
    "myringitis": ["myringitis", "bullous"],
    "retraction": ["retraction", "retracted", "recttraction", "retraction pocket", 'rectraction'],
    "thickened": ["thickened", 'thickened membrane', 'thickened tympanic membrane'],
    "foreign body": ["foreign body"],
    "ear canal mass": [
        "mass", "middle ear mass", "ear canal mass", "osteoma", "fibrosis",
        "ear canal fibrosis",    # [新增] 具体描述 (AM1152R)
        "encephalocele"          # [新增] 脑膨出，虽然罕见，但在耳镜下表现为肿物/Mass (AM1144R)
        ],
    "otoscopy artifact": [
        "prosthesis", 
        "drop residue", 
        "dried drops", 
        "residue",
        "water in ear"           # [新增] 冲洗后的残留，属于伪影 (AJM8L)
        ],
    "exostoses": ["exostoses", "exostosies"],
    "otitis externa": [
        "otitis externa", "acute otitis externa",
        "oe"                     # [新增] 常用缩写 (MI108L)
        ],
    'post surgical': [
        'ps',
        "postsurgical",      
        "cartilage graft"        # [新增] 手术痕迹 (AJM82R)
        ],
    'cartilage': ['cartilage'] # what does this mean?
}

LABEL_LOOKUP = {}
for group, kws in GROUP_KEYWORDS.items():
    for kw in kws:
        LABEL_LOOKUP[kw.lower()] = group

def is_unable_to_visualize(label: str) -> bool:
    return label.strip().lower() == "unable to visualize tm"

def normalize_and_group_labels(entry, unmatched_list):
    """
    Map label1/2/3 in-place to coarse groups when possible.
    Record unmatched original labels for manual review.
    """
    for key in ["label1", "label2", "label3"]:
        raw = entry.get(key, "")
        raw = (raw or "").strip().lower()
        if not raw:
            entry[key] = ""
            continue

        mapped = LABEL_LOOKUP.get(raw)
        if mapped:
            entry[key] = mapped
        else:
            # Keep original, log as unmatched for inspection
            entry[key] = raw
            unmatched_list.append({
                "video_number": entry["video_number"],
                "video_ID": entry["video_ID"],
                "video_path": entry["video_path"],
                "label_field": key,
                "original_label": raw,
            })

# ======================
# Video indexing
# ======================

def index_videos(root_dir):
    """
    Walk once and build:
        { <stem_no_ext>: [full_path1, full_path2, ...] }
    Only for VALID_EXTS.
    """
    index = defaultdict(list)
    for r, _, files in os.walk(root_dir):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in [e.lower() for e in VALID_EXTS]:
                stem = os.path.splitext(fname)[0].strip()
                index[stem].append(os.path.join(r, fname))
    return index

def get_video_path(video_index, image_id):
    """
    Resolve a single path from index; if multiple, pick first deterministically.
    """
    candidates = video_index.get(image_id)
    if not candidates:
        return None
    if len(candidates) > 1:
        # You can add a print/log here if you want to inspect duplicates
        # print(f"[WARN] Multiple videos for ID {image_id}, using {candidates[0]}")
        pass
    return candidates[0]

# ======================
# Label extraction helpers
# ======================

def extract_labels_prospective(row, normal_col="Normal? Y or N"):
    """
    Shared logic for 2023_2024 and 2024_2025 style forms:
    Columns:
        - 'Normal? Y or N'
        - 'Why abnormal?'
        - 'Why abnormal?.1'
        - '2n abnormality'
    """
    is_normal = str(row.get(normal_col, "")).strip().upper() == "Y"

    a = clean_label(row.get("Why abnormal?", ""))
    b = clean_label(row.get("Why abnormal?.1", ""))
    c = clean_label(row.get("2n abnormality", ""))

    if is_normal:
        # If no abnormal reasons, mark as normal
        if not a and not b:
            return "normal", "", ""
        # If reasons are filled even though Normal=Y, respect them
        if a:
            return a, b, ""
        if b:
            return b, "", ""
        return "", "", ""  # fallback, should be rare
    else:
        # Not normal: use provided reasons; if all empty, treat as normal
        if not a and not b and not c:
            return "normal", "", ""
        return a, b, c

# ======================
# Processing blocks
# ======================

def process_2019_2021(video_index, start_video_number):
    annotations = []
    df = pd.read_excel(EXCEL_2019_2021)

    video_number = start_video_number

    for _, row in df.iterrows():
        image_name = str(row["ImageName"]).strip()

        label1 = clean_label(row.get("Primary Diagnosis ", ""))
        label2 = clean_label(row.get("Abnormality 2", ""))
        label3 = clean_label(row.get("Abnormality 3", ""))

        # Handle "Uncategorized" -> shift labels
        if label1.lower() == "uncategorized":
            label1, label2, label3 = label2, label3, ""

        # Skip if any label indicates unable to visualize
        if any(is_unable_to_visualize(lbl) for lbl in [label1, label2, label3]):
            continue

        video_path = get_video_path(video_index, image_name)
        if video_path:
            annotations.append({
                "video_number": video_number,
                "video_ID": image_name,
                "video_path": video_path,
                "label1": label1.lower(),
                "label2": label2.lower(),
                "label3": label3.lower(),
            })
            video_number += 1
        else:
            print(f"[2019_2021] Video {image_name} not found.")

    return annotations, video_number


def process_2023_2024(video_index, start_video_number):
    annotations = []
    video_number = start_video_number

    df = pd.read_excel(EXCEL_2023_2024, sheet_name="dataset")

    for _, row in df.iterrows():
        image_id = str(row["ID"]).strip()
        label1, label2, label3 = extract_labels_prospective(row)

        # Skip if any label is "unable to visualize tm"
        if any(is_unable_to_visualize(lbl) for lbl in [label1, label2, label3]):
            continue

        video_path = get_video_path(video_index, image_id)
        if video_path:
            annotations.append({
                "video_number": video_number,
                "video_ID": image_id,
                "video_path": video_path,
                "label1": label1.lower(),
                "label2": label2.lower(),
                "label3": label3.lower(),
            })
            video_number += 1
        else:
            print(f"[2023_2024] Video for ID {image_id} not found.")

    return annotations, video_number


def process_2024_2025(start_video_number):
    """
    For each *Data* folder under 2024_2025, match to corresponding *Images* folder,
    index videos once per Images folder, and parse valid sheets.
    """
    annotations = []
    video_number = start_video_number

    for folder in os.listdir(BASE_2024_2025_ROOT):
        data_folder_path = os.path.join(BASE_2024_2025_ROOT, folder)
        if not (os.path.isdir(data_folder_path) and "Data" in folder):
            continue

        # Matching Images folder
        images_folder = folder.replace("Data", "Images")
        images_folder_path = os.path.join(BASE_2024_2025_ROOT, images_folder)
        if not os.path.isdir(images_folder_path):
            print(f"[2024_2025] ⚠️ No matching images folder for: {folder}")
            continue

        # Index videos for this images folder once
        video_index = index_videos(images_folder_path)

        # Scan Excel files within this Data folder
        for file in os.listdir(data_folder_path):
            fname = file.strip()  # 防止前后空格
            lower = fname.lower()
            if not lower.endswith(".xlsx"):
                continue
            # 跳过以 review_results 开头的 xlsx
            if lower.startswith("review_results"):
                continue

            excel_path = os.path.join(data_folder_path, file)

            try:
                xls = pd.ExcelFile(excel_path)
            except Exception as e:
                print(f"[2024_2025] ❌ Failed to open {excel_path}: {e}")
                continue

            for sheet in xls.sheet_names:
                if sheet not in VALID_SHEETS:
                    continue

                try:
                    df = pd.read_excel(excel_path, sheet_name=sheet)
                    print(f"[2024_2025] Opened: {excel_path} (sheet: {sheet})")
                except Exception as e:
                    print(f"[2024_2025] ❌ Failed to read sheet '{sheet}' from {file}: {e}")
                    continue

                for _, row in df.iterrows():
                    image_id = str(row["ID"]).strip().replace(" ", "")

                    label1, label2, label3 = extract_labels_prospective(row)

                    if any(is_unable_to_visualize(lbl) for lbl in [label1, label2, label3]):
                        continue

                    video_path = get_video_path(video_index, image_id)
                    if video_path:
                        annotations.append({
                            "video_number": video_number,
                            "video_ID": image_id,
                            "video_path": video_path,
                            "label1": label1.lower(),
                            "label2": label2.lower(),
                            "label3": label3.lower(),
                        })
                        video_number += 1
                    # else: silently ignore missing unless you want logging

    return annotations, video_number

# ======================
# Main assembly
# ======================

def main():
    annotations = []
    unmatched = []
    video_number = 1

    # Pre-index stable roots
    print("[Index] 2019_2021 videos...")
    index_2019 = index_videos(VIDEO_2019_2021_ROOT)

    print("[Index] 2023_2024 videos...")
    index_2023 = index_videos(VIDEO_2023_2024_ROOT)

    # 2019-2021
    print("[Process] 2019_2021...")
    ann_2019, video_number = process_2019_2021(index_2019, video_number)
    annotations.extend(ann_2019)

    # 2023-2024
    print("[Process] 2023_2024...")
    ann_2023, video_number = process_2023_2024(index_2023, video_number)
    annotations.extend(ann_2023)

    # 2024-2025 (dynamic; re-runs pick up new files)
    print("[Process] 2024_2025 (dynamic)...")
    ann_2024_2025, video_number = process_2024_2025(video_number)
    annotations.extend(ann_2024_2025)

    # Normalize & group labels, track unmatched
    for entry in annotations:
        normalize_and_group_labels(entry, unmatched)

    # Save unmatched labels for manual curation
    with open(OUTPUT_UNMATCHED_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "video_number",
                "video_ID",
                "video_path",
                "label_field",
                "original_label",
            ],
        )
        writer.writeheader()
        for row in unmatched:
            writer.writerow(row)

    # Save annotations
    with open(OUTPUT_UPDATED_JSON, "w") as f:
        json.dump(annotations, f, indent=2)

    print(f"✅ Done. Total videos annotated: {len(annotations)}")
    print(f"   Unmatched fine-grained labels: {len(unmatched)} "
          f"(see {OUTPUT_UNMATCHED_CSV})")

# ==========================================
    # FIXED: Counting and Statistics Printing
    # ==========================================
    df_results = pd.DataFrame(annotations)

    print("\n" + "="*40)
    print("           FINAL DATA REPORT")
    print("="*40)
    
    total_count = len(df_results)
    print(f"TOTAL VIDEOS MATCHED: {total_count}")

    if total_count > 0:
        # Define our "Top Categories"
        top_cats = ["normal", "effusion", "perforation", "aom", "retraction", "tube", "tympanosclerosis"]
        
        # Create a copy for counting to avoid modifying the original data
        temp_label1 = df_results['label1'].copy()
        
        # If the label is NOT in our top list, rename it to 'others'
        temp_label1 = temp_label1.apply(lambda x: x if x in top_cats else "others")
        
        # Get counts
        counts = temp_label1.value_counts()

        print("\nCATEGORIES BREAKDOWN:")
        print(f"{'CATEGORY':<20} | {'COUNT':<10}")
        print("-" * 35)
        
        # Manually print for perfect alignment
        for category, count in counts.items():
            print(f"{category:<20} | {count:<10}")
    else:
        print("\n[!] No videos were successfully processed.")
    
    print("="*40)
if __name__ == "__main__":
    main()

# %%


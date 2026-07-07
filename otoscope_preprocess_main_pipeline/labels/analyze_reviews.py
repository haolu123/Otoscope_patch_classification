#%%
#%%
import pandas as pd
import os
import glob

def analyze_video_reviews(root_dir):
    """
    Reads review_results.xlsx from all "NCH Data*" folders under the specified root_dir 
    and performs statistics. 
    Includes N/A (NEW VIDEO) statistics and percentages for each section.
    """
    print(f"Searching directory: {root_dir}")
    
    if not os.path.exists(root_dir):
        print(f"Error: Path not found {root_dir}")
        return

    # 1. Set file search path
    file_pattern = os.path.join(root_dir, "NCH Data*", "review_results.xlsx")
    files = glob.glob(file_pattern)

    # Recursive search fallback
    if not files:
        print("Standard pattern found no files, attempting recursive search...")
        recursive_pattern = os.path.join(root_dir, "**", "review_results.xlsx")
        files = glob.glob(recursive_pattern, recursive=True)

    if not files:
        print("No review_results.xlsx files found.")
        return

    print(f"Found {len(files)} files, reading...")

    all_data = []

    # 2. Read and merge all Excel files
    for file in files:
        try:
            df = pd.read_excel(file)
            # Add source folder info
            df['Source_Folder'] = os.path.basename(os.path.dirname(file))
            all_data.append(df)
        except Exception as e:
            print(f"Error reading file {file}: {e}")

    if not all_data:
        print("No data available to process.")
        return

    full_df = pd.concat(all_data, ignore_index=True)

    # 3. Data Cleaning
    full_df.columns = full_df.columns.str.strip()
    
    required_columns = ['Original D1', 'Review D1 Agreement', 'Review D2 Agreement']
    for col in required_columns:
        if col not in full_df.columns:
            print(f"Error: Column '{col}' missing in data")
            return
        full_df[col] = full_df[col].astype(str).str.strip()

    # 4. Statistical Analysis

    # --- A. Overall Statistics & N/A (NEW VIDEO) ---
    total_videos = len(full_df)
    
    # Identify New Video (case insensitive)
    new_video_mask = full_df['Original D1'].str.lower() == 'n/a (new video)'
    new_video_count = new_video_mask.sum()
    new_video_pct = (new_video_count / total_videos * 100) if total_videos > 0 else 0
    
    # Identify Valid Videos (Not New Video)
    valid_df = full_df[~new_video_mask].copy()
    valid_video_count = len(valid_df)

    print(f"\n{'='*10} Overall Statistics (Base: Total Videos) {'='*10}")
    print(f"Total Videos: {total_videos}")
    print(f"- N/A (New Video): {new_video_count} ({new_video_pct:.2f}%)")
    print(f"- Valid Videos (Used for Agreement Analysis): {valid_video_count} ({100 - new_video_pct:.2f}%)")

    # --- B. Review D1 Agreement Distribution (Base: Valid Videos) ---
    if valid_video_count > 0:
        # Format to Title Case
        valid_df['Review D1 Agreement'] = valid_df['Review D1 Agreement'].str.title()
        
        # Calculate Counts
        d1_counts = valid_df['Review D1 Agreement'].value_counts()
        # Calculate Percentages
        d1_pcts = valid_df['Review D1 Agreement'].value_counts(normalize=True) * 100
        
        print(f"\n{'='*10} Review D1 Agreement Distribution (Base: Valid Videos) {'='*10}")
        
        # Print as a formatted DataFrame
        stats_df = pd.DataFrame({
            'Count': d1_counts,
            'Percentage': d1_pcts.map('{:.2f}%'.format)
        })
        print(stats_df)
    else:
        print("\nNo valid videos available for analysis.")

    # --- C. Review D1 Agree BUT Review D2 Disagree ---
    if valid_video_count > 0:
        # Use lowercase for logic to ensure accuracy
        d1_agree_mask = valid_df['Review D1 Agreement'].str.lower() == 'agree'
        d2_disagree_mask = valid_df['Review D2 Agreement'].str.lower() == 'disagree'
        
        conflict_df = valid_df[d1_agree_mask & d2_disagree_mask]
        conflict_count = len(conflict_df)
        conflict_pct = (conflict_count / valid_video_count * 100)

        print(f"\n{'='*10} Conflict Detection (D1 Agree & D2 Disagree) {'='*10}")
        print(f"Count: {conflict_count}")
        print(f"Percentage of Valid Videos: {conflict_pct:.2f}%")
        
        if conflict_count > 0:
            print("\nSample Videos (First 5):")
            print(conflict_df[['Video Name', 'Source_Folder']].head(5).to_string(index=False))

if __name__ == "__main__":
    # Your data path
    target_path = '/isilon/datalake/gurcan_rsch/original/otoscope/Autoscope/otoscope_videos/2024_2025'
    analyze_video_reviews(target_path)
# %%
# %%

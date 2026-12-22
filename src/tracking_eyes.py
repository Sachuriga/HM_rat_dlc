import argparse
import os
import re
import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List, Tuple

def add_region_column(
    df: pd.DataFrame,
    x_col: str = "Rat_X",
    y_col: str = "Rat_Y",
    img_w: int = 1176,
    img_h: int = 712,
    region_w: int = 196,
    region_h: int = 356,
    start_index: int = 0,
    out_col: str = "region_id",
) -> pd.DataFrame:
    """
    Add a region label to df based on (x, y) pixel coordinates.
    Grid: 6 columns × 2 rows (12 regions), each 196x356.
    """
    df[out_col] = np.nan
    
    if x_col not in df.columns or y_col not in df.columns:
        return df

    valid_rows = df[x_col].notna() & df[y_col].notna()

    if valid_rows.any():
        n_cols = img_w // region_w  
        n_rows = img_h // region_h  

        x = np.clip(df.loc[valid_rows, x_col].to_numpy(), 0, img_w - 1)
        y = np.clip(df.loc[valid_rows, y_col].to_numpy(), 0, img_h - 1)

        col = (x // region_w).astype(int)
        row = (y // region_h).astype(int)

        region_id = (row * n_cols + col + start_index).astype(int)
        df.loc[valid_rows, out_col] = region_id

    return df

def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.findall(r'\d+|\D+', s)]

def find_video_for_region(region_idd: int | str, video_dir: str | Path) -> Optional[Path]:
    region_id = int(region_idd) + 1
    video_dir = Path(video_dir)
    
    if region_id < 10:
        pattern = f"eye0{region_id}*.mp4"
    else:
        pattern = f"eye{region_id}*.mp4"
        
    matches = sorted(video_dir.rglob(pattern), key=lambda p: _natural_key(p.name))
    return matches[0] if matches else None

def extract_frame_from_video(video_path: Path, frame_idx: int) -> Tuple[bool, Optional[np.ndarray], Optional[str]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, None, f"Could not open video: {video_path}"

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_idx < 0 or frame_idx >= total_frames:
        cap.release()
        return False, None, f"Frame index {frame_idx} out of range [0, {total_frames-1}] for {video_path.name}"

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        return False, None, f"Failed to read frame {frame_idx} from {video_path.name}"
    return True, frame, None

def extract_video_from_df(
    df: pd.DataFrame,
    video_dir: str | Path,
    output_video: str | Path,
    region_col: str = "region_id",
    filename_col: Optional[str] = None,
    fps: float = 30.0,
    fourcc_str: str = "mp4v",
) -> Path:
    """
    For each row in df, find the corresponding video & frame and write the frame
    into a single output video, while streaming it to the screen.
    """
    if region_col not in df.columns:
        raise ValueError(f"Missing required column '{region_col}' in DataFrame.")

    video_dir = Path(video_dir)
    output_video = Path(output_video)
    output_video.parent.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    writer: Optional[cv2.VideoWriter] = None
    target_size: Optional[Tuple[int, int]] = None

    total_rows = len(df)
    bar_length = 30 

    for i, (row_idx, row) in enumerate(df.iterrows(), start=1):
        try:
            region_id = row[region_col]

            if pd.isna(region_id):
                continue
            
            region_id = int(region_id)
            frame_idx = int(row_idx)

            if filename_col and filename_col in df.columns and pd.notna(row.get(filename_col)):
                candidate = Path(row[filename_col])
                video_path = candidate if candidate.is_absolute() else (video_dir / candidate)
                if not video_path.exists():
                    video_path = find_video_for_region(region_id, video_dir)
            else:
                video_path = find_video_for_region(region_id, video_dir)

            if video_path is None or not video_path.exists():
                errors.append(f"[Row {row_idx}] No video found for region_id={region_id}")
                continue

            ok, frame_bgr, err = extract_frame_from_video(video_path, frame_idx)
            if not ok or frame_bgr is None:
                errors.append(f"[Row {row_idx}] {err}")
                continue

            if region_id > 5:
                frame_bgr = cv2.flip(frame_bgr, 0)

            h, w = frame_bgr.shape[:2]

            if writer is None:
                target_size = (w, h)
                fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
                writer = cv2.VideoWriter(str(output_video), fourcc, fps, target_size)
                if not writer.isOpened():
                    raise IOError(f"Could not open VideoWriter for {output_video}")

            if (w, h) != target_size:
                frame_bgr = cv2.resize(frame_bgr, target_size)

            writer.write(frame_bgr)

            # --- NEW STREAMING CODE ---
            cv2.imshow("Frame Stream", frame_bgr)
            
            # Wait 1 ms to update the window. If 'q' is pressed, break the loop.
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\nStreaming interrupted by user. Saving compiled frames so far...")
                break
            # --------------------------

        finally:
            progress = i / total_rows
            filled = int(bar_length * progress)
            bar = "#" * filled + "-" * (bar_length - filled)
            sys.stdout.write(f"\rProcessing rows: [{bar}] {progress*100:5.1f}%")
            sys.stdout.flush()

    # --- CLEANUP ---
    if writer is not None:
        writer.release()
        
    cv2.destroyAllWindows() # Close the stream window

    if total_rows > 0:
        sys.stdout.write("\n")

    if errors:
        print("\nSome items could not be processed:")
        for e in errors[:10]:
            print("  -", e)
        if len(errors) > 10:
            print(f"  ... and {len(errors)-10} more")

    return output_video


# --- MAIN WRAPPER FUNCTION ---

def process_tracking_data(ip_folder: str, op_folder: str, csv_filename: Optional[str] = None):
    """
    Main function to search for data, process coordinates, and generate a video.
    """
    ip_path = Path(ip_folder)
    op_path = Path(op_folder)
    
    # 1. Ensure output directory exists
    op_path.mkdir(parents=True, exist_ok=True)
    
    # 2. Locate the CSV file
    if csv_filename:
        csv_file = Path(csv_filename)
    else:
        # Recursively search for a CSV in the input and output folders
        csv_files = list(op_path.rglob("*_Full.csv")) + list(ip_path.rglob("*_Full.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV file found in {ip_path} or {op_path}.")
        csv_file = csv_files[0]
        
    print(f"Found tracking data: {csv_file}")
    
    # 3. Read and process DataFrame
    df = pd.read_csv(csv_file)
    df = add_region_column(df)
    
    # 4. Extract and build video
    output_vid_path = op_path / "collected_frames.mp4"
    print(f"Sourcing videos from: {ip_path}")
    print(f"Exporting compiled video to: {output_vid_path}")
    print("Press 'q' in the video window to stop early.\n")
    
    out_vid = extract_video_from_df(
        df=df,
        video_dir=ip_path,
        output_video=output_vid_path,
        region_col="region_id",
        fps=30.0,
    )
    
    print("\nSuccessfully wrote video to:", out_vid)
    return out_vid

# --- USAGE EXAMPLE ---
if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Build one video that follows the rat across the cameras.")
    parser.add_argument("input_folder", help="folder with the eye*.mp4 videos")
    parser.add_argument("output_folder", help="folder for collected_frames.mp4")
    parser.add_argument("--csv", help="tracking CSV (default: first *_Full.csv in the output or input folder)")
    args = parser.parse_args()
    
    # Run the processor
    process_tracking_data(args.input_folder, args.output_folder, args.csv)

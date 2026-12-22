# HM_rat_dlc

Builds one video that follows a rat across the 12 HexMaze cameras ("eyes"), using
tracked positions to pick the right camera for each frame.

## Requirements

Python 3.10 or newer, and:

```bash
pip install opencv-python numpy pandas
```

## Input

- A tracking file named `*_Full.csv` with the columns `Rat_X` and `Rat_Y`, in pixels of the
  1176 x 712 stitched image. Each row number is used as the video frame number.
- One video per camera, named `eye01*.mp4` to `eye12*.mp4`.

The image is divided into 6 x 2 regions, one per camera. Frames from the second row
(`eye07` to `eye12`) are flipped vertically.

## Usage

Set `IP_FOLDER` (input) and `OP_FOLDER` (output) at the bottom of the script, then run:

```bash
python src/tracking_eyes.py
```

The result is saved as `collected_frames.mp4` in the output folder. Press `q` in the
preview window to stop early and keep the frames written so far.

`debug.py` does the same without the preview window and prints extra information, such as
how many rows had no position.

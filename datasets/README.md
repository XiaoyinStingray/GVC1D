# 📦 Datasets

## 📂 Directory Structure
This directory contains the training and evaluation datasets used in GVC1D. Below is an overview of the expected directory layout — some large files are not included in the repository and need to be downloaded separately (see instructions for each dataset below).
```
datasets/
├── README.md                                # This file
├── openvid_train.txt                        # Training video path list for OpenVid-HD 
├── videos_test_resize_sample_gap8.txt       # Test image-pair path list for resize evaluation
│
├── OpenVid_HD/                              # OpenVid-HD video dataset (training)
│   └── videos/
│       └── *.mp4                            
│
├── vimeo_train_jpg/                         # Vimeo training dataset
│   └── video/
│       └── vimeo_train_jpg/
│           ├── description.json             # Sequence metadata (height, width, path, frames, seq_length)
│           └── ...                          # Image sequence folders referenced by description.json
│
├── vimeo_train32_360p_2/                    # Vimeo training dataset
│   └── video/
│       └── vimeo_train32_360p_2/
│           ├── description.json             # Sequence metadata
│           └── ...                          # Image sequence folders referenced by description.json
│
└── PNG_BT709/                               # Test image sequences (PNG frames, BT.709 color space)
    ├── HEVC_B/                              # HEVC Class B test sequences
    │   ├── description.json                 # Sequence metadata (height, width, path, frames, seq_length)
    │   ├── BQTerrace_1920x1080_60/
    │   ├── BasketballDrive_1920x1080_50/
    │   ├── Cactus_1920x1080_50/
    │   ├── Kimono1_1920x1080_24/
    │   └── ParkScene_1920x1080_24/
    │       └── im00001.png ... im?????.png  # Sequential PNG frames (im00001.png, im00002.png, ...)
    ├── MCL-JCV/                             # MCL-JCV test sequences
    │   ├── description.json                 # Sequence metadata
    │   ├── videoSRC01_1920x1080_30/
    │   ├── videoSRC02_1920x1080_30/
    │   └── ... (videoSRC01 ~ videoSRC30)    # 30 video sequences
    │       └── im00001.png ... im?????.png
    └── UVG/                                 # UVG test sequences
        ├── description.json                 # Sequence metadata
        ├── Beauty_1920x1080_120fps_420_8bit_YUV/
        ├── Bosphorus_1920x1080_120fps_420_8bit_YUV/
        ├── HoneyBee_1920x1080_120fps_420_8bit_YUV/
        ├── Jockey_1920x1080_120fps_420_8bit_YUV/
        ├── ReadySteadyGo_1920x1080_120fps_420_8bit_YUV/
        ├── ShakeNDry_1920x1080_120fps_420_8bit_YUV/
        └── YachtRide_1920x1080_120fps_420_8bit_YUV/
            └── im00001.png ... im?????.png
```

## 🎬 OpenVid-HD

Download the OpenVid-HD MP4 videos from the official repository: [NJU-PCALab/OpenVid-1M](https://github.com/NJU-PCALab/OpenVid-1M).

After downloading, place the `.mp4` files under `datasets/OpenVid_HD/videos/`. The training path list `openvid_train.txt` references videos in this directory (one path per line, e.g. `datasets/OpenVid_HD/videos/xxxx.mp4`).

## 🎞️ vimeo_train_jpg

The Vimeo training dataset is derived from the [Vimeo-90K](http://toflow.csail.mit.edu/) dataset. Download the original data from the TOFlow project page.

After downloading, extract and organize the image sequences under `datasets/vimeo_train_jpg/video/vimeo_train_jpg/`, with a `description.json` file describing each sequence's metadata (height, width, path, frames, seq_length). This dataset is used for **codec stage1 & stage2** training at low resolution.

## 🎞️ vimeo_train32_360p_2

This dataset is built from the original Vimeo videos downloaded via the [original_vimeo_links.txt](https://github.com/anchen1011/toflow/blob/master/data/original_vimeo_links.txt). The processing pipeline is as follows:

1. **Download** the original Vimeo videos using the links above.
2. **Scene detection** — apply scene change detection to split each video into single-scene clips.
3. **Random sampling** — randomly sample 32-frame subsequences from each clip at 360p resolution.

The resulting image sequences are placed under `datasets/vimeo_train32_360p_2/video/vimeo_train32_360p_2/`, with a `description.json` describing each sequence's metadata. This dataset is used for **codec stage3** training.

<details>
<summary>Scene detection & sampling example code</summary>

```bash
pip install scenedetect[opencv]
```

```python
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector
import cv2
import os
import random

def detect_and_sample(video_path, output_dir, num_frames=32, target_height=360, threshold=27.0):
    """Use PySceneDetect to split video into scenes, then sample 32-frame clips at 360p."""
    # Scene detection
    video = open_video(video_path)
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    scene_manager.detect_scenes(video)
    scene_list = scene_manager.get_scene_list()

    # Read video properties
    cap = cv2.VideoCapture(video_path)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = target_height / orig_h
    target_width = int(orig_w * scale)

    clip_idx = 0
    for scene in scene_list:
        start = scene[0].get_frames()
        end = scene[1].get_frames()
        scene_length = end - start

        if scene_length < num_frames:
            continue

        # Random start within the scene
        rand_start = random.randint(start, end - num_frames)
        clip_dir = os.path.join(output_dir, f"clip_{clip_idx:05d}")
        os.makedirs(clip_dir, exist_ok=True)

        cap.set(cv2.CAP_PROP_POS_FRAMES, rand_start)
        for f in range(num_frames):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (target_width, target_height))
            cv2.imwrite(os.path.join(clip_dir, f"im{f+1:05d}.png"), frame)

        clip_idx += 1

    cap.release()
    print(f"Extracted {clip_idx} clips from {video_path}")
```

</details>

## 🧪 PNG_BT709

Test image sequences converted to RGB PNG frames (BT.709 color space). We downloaded the original test videos from three standard benchmark datasets and converted them to RGB PNG format:

- **HEVC Class B** — 5 sequences (1920x1080), from the [HEVC Common Test Conditions](https://ieeexplore.ieee.org/document/6317156)
- **MCL-JCV** — 30 sequences (1920x1080), from the [MCL-JCV dataset](https://mcl.usc.edu/mcl-jcv-dataset/)
- **UVG** — 7 sequences (1920x1080, 120fps), from the [Ultra Video Group](http://ultravideo.fi/#702)

Each subset directory contains a `description.json` file that describes the sequence metadata (height, width, path, frames, seq_length). Refer to the corresponding `description.json` for details on the specific sequences and frame lists.

## 🙏 Acknowledgements

We gratefully acknowledge the following datasets and their authors for making their data publicly available:

- **OpenVid-1M / OpenVid-HD** — [NJU-PCALab/OpenVid-1M](https://github.com/NJU-PCALab/OpenVid-1M)
- **Vimeo-90K** — Xue et al., [TOFlow: Video Enhancement with Task-Oriented Flow](http://toflow.csail.mit.edu/)
- **HEVC Common Test Conditions** — Bossen, [Common Test Conditions and Software Reference Configurations](https://ieeexplore.ieee.org/document/6317156)
- **MCL-JCV** — Wang et al., [MCL-JCV: A JND-Based H.264/AVC Video Quality Assessment Dataset](https://mcl.usc.edu/mcl-jcv-dataset/)
- **UVG** — Mercat et al., [Ultra Video Group Dataset](http://ultravideo.fi/#702)

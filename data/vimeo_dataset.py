'''
Vimeo / generic video-folder training dataset.

Loads image sequences described by a description.json config, applies
random zoom, random/center crop, random horizontal flip, and
configurable frame sampling with max-distance constraint.

Returns tensors of shape [frame_num, 3, patch_h, patch_w] in [0, 1].

Key tunable parameters (in VideoFolder.__init__):
  patch_h, patch_w:       output crop size
  frame_num:              frames per sample (default 5)
  crop_method:            'random' or 'center'
  max/min_zoom_factor:    random zoom range (1.0 = no zoom)
  random_flip:            horizontal flip augmentation (default True)
  frame_selection:        'random' (with max_frame_distance) or 'fix'
  max_frame_distance:     max gap between consecutive sampled frames (default 6)
  sequence_repeat:        repeat sequence list N times per epoch (default 4)
  disable_random:         force deterministic mode (center crop, no flip/zoom, fixed frames)
'''
import os
import json
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class VideoFolder(Dataset):
    """
    Training dataset that loads multi-frame sequences from an image folder,
    with random zoom, crop, flip, and temporal sampling augmentations.

    Expects a description.json in root_folder_path with either:
      - a list of seq dicts (each with 'height', 'width', 'path', 'frames', 'seq_length')
      - a dict with 'seqs' list and shared 'frames' list
    """
    def __init__(self, root_folder_path, patch_h, patch_w, frame_num=5, crop_method='random',
                 max_zoom_factor=1.0, min_zoom_factor=1.0, random_flip=True,
                 frame_selection='random', max_frame_distance=6, disable_random=False,
                 sequence_repeat=4):
        self.root_folder_path = f"{root_folder_path}/../"  # go up one level to reach image root

        # description.json: list of seqs, or dict with "seqs" and shared "frames"
        with open(os.path.join(root_folder_path, 'description.json')) as json_file:
            cfg = json.load(json_file)
            if isinstance(cfg, list):
                self.seqs = cfg
                self.frames = None  # per-sequence frame lists
            else:
                assert isinstance(cfg, dict)
                self.seqs = cfg["seqs"]
                self.frames = cfg["frames"]  # shared frame list across sequences

        # Repeat sequences to increase effective epoch size
        self.seqs = self.seqs * sequence_repeat
        self.dataset_length = len(self.seqs)
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.frame_num = frame_num
        self.crop_method = crop_method
        assert max_zoom_factor >= min_zoom_factor
        self.max_zoom_factor = max_zoom_factor
        self.min_zoom_factor = min_zoom_factor
        self.enable_random_zoom = max_zoom_factor > 1.01 or max_zoom_factor < 0.99 or \
            min_zoom_factor > 1.01 or min_zoom_factor < 0.99
        self.random_flip = random_flip
        self.frame_selection = frame_selection
        self.max_frame_distance = max_frame_distance
        self.disable_random = disable_random

        # Override all randomness for deterministic evaluation
        if self.disable_random:
            self.crop_method = 'center'
            self.max_zoom_factor = 1.0
            self.min_zoom_factor = 1.0
            self.enable_random_zoom = False
            self.random_flip = False
            self.frame_selection = 'fix'
            self.max_frame_distance = 1

    def set_frame_num(self, frame_num):
        self.frame_num = frame_num

    def set_patch_size(self, patch_width, patch_height):
        self.patch_w = patch_width
        self.patch_h = patch_height

    def __getitem__(self, index):
        seq = self.seqs[index]
        height = seq['height']
        width = seq['width']
        seq_path = seq['path']

        # --- Frame index selection ---
        img_indexes = []
        if self.frame_selection == 'fix':
            # Take the first frame_num frames in order
            img_indexes = range(0, self.frame_num)
        elif self.frame_selection == 'random':
            if self.frame_num < seq["seq_length"]:
                # Random sample, then sort (randomly forward or reverse)
                img_indexes = random.sample(range(0, seq["seq_length"]), self.frame_num)
                is_reverse_order = random.choice([True, False])
                img_indexes.sort(reverse=is_reverse_order)
                # Clamp consecutive frame gaps to max_frame_distance
                for i in range(1, len(img_indexes), 1):
                    pre_index = img_indexes[i-1]
                    cur_index = img_indexes[i]
                    if is_reverse_order:
                        if cur_index < pre_index - self.max_frame_distance:
                            cur_index = random.randint(
                                pre_index - self.max_frame_distance, pre_index - 1)
                            img_indexes[i] = cur_index
                    else:
                        if cur_index > pre_index + self.max_frame_distance:
                            cur_index = random.randint(
                                pre_index + 1, pre_index + self.max_frame_distance)
                            img_indexes[i] = cur_index
            else:
                # Bounce-back: 0,1,...,N-1,N-2,...,1,0,1,... until enough frames
                increasing = True
                frame_index = 0
                while len(img_indexes) < self.frame_num:
                    img_indexes.append(frame_index)
                    if increasing:
                        if frame_index == seq["seq_length"] - 1:
                            frame_index -= 1
                            increasing = False
                        else:
                            frame_index += 1
                    elif not increasing:
                        if frame_index == 0:
                            frame_index += 1
                            increasing = True
                        else:
                            frame_index -= 1
        else:
            assert False, f"Unknown frame_selection mode: {self.frame_selection}"

        # --- Random zoom ---
        if self.enable_random_zoom:
            zoom_factor = random.uniform(self.min_zoom_factor, self.max_zoom_factor)
            scaled_width = int(width * zoom_factor)
            scaled_height = int(height * zoom_factor)
        else:
            scaled_width = width
            scaled_height = height

        # --- Random horizontal flip ---
        flip = False
        if self.random_flip:
            flip = random.choice([True, False])

        # --- Symmetric zero-padding so image >= (patch_h, patch_w) ---
        pad_height = max(0, self.patch_h - scaled_height)
        pad_width = max(0, self.patch_w - scaled_width)
        pad_size = ((0, 0),
                    (pad_height // 2, pad_height - pad_height // 2),
                    (pad_width // 2, pad_width - pad_width // 2))
        padded_height = scaled_height + pad_height
        padded_width = scaled_width + pad_width

        # --- Crop origin ---
        if self.crop_method == 'center':
            y = (padded_height - self.patch_h) // 2
            x = (padded_width - self.patch_w) // 2
        elif self.crop_method == 'random':
            y = random.randint(0, padded_height - self.patch_h)
            x = random.randint(0, padded_width - self.patch_w)
        else:
            assert False, f"Unknown crop_method: {self.crop_method}"

        # --- Load, augment, and crop each frame ---
        video_data = []
        for img_index in img_indexes:
            # Resolve frame path from per-seq or shared frame list
            if self.frames is None:
                img_path = os.path.join(self.root_folder_path, seq_path, seq['frames'][img_index])
            else:
                img_path = os.path.join(self.root_folder_path, seq_path, self.frames[img_index])
            img = Image.open(img_path).convert("RGB")
            if self.enable_random_zoom:
                img = img.resize((scaled_width, scaled_height), Image.BILINEAR)
            if flip:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            img = np.array(img).transpose(2, 0, 1).astype(np.uint8)  # [3, H, W]
            img = np.pad(img, pad_size, mode='constant')
            img = img[:, y:y+self.patch_h, x:x+self.patch_w]
            img = torch.as_tensor(img.astype(np.float32) / 255.0, dtype=torch.float32)
            video_data.append(img)

        video_data = torch.stack(video_data, dim=0)  # [frame_num, 3, patch_h, patch_w]
        return video_data

    def __len__(self):
        return self.dataset_length

'''
Test dataset for video sequence evaluation.

Loads image sequences described by a description.json config file,
applies symmetric zero-padding and center crop to (patch_h, patch_w),
and returns tensors of shape [frame_num, 3, patch_h, patch_w] in [0, 1].

The padding + center-crop pipeline matches the training preprocessor in
openvid_dataset.py, ensuring consistent evaluation.
'''
import os
import json

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class test_dataset(Dataset):
    """
    Dataset that reads image sequences from a folder structure defined
    by description.json, then pads and center-crops each frame to a
    fixed (patch_h, patch_w) patch size.

    Args:
        root_folder_path: directory containing description.json.
        patch_h, patch_w: output spatial dimensions after pad + crop.
        frame_num: number of frames to load per sequence, or 'all'.
    """
    def __init__(self, root_folder_path, patch_h, patch_w, frame_num=5):
        self.root_folder_path = f"{root_folder_path}/../"  # go up one level to reach image root

        # description.json can be a list of seqs or a dict with "seqs" and "frames" keys
        with open(os.path.join(root_folder_path, 'description.json')) as json_file:
            cfg = json.load(json_file)
            if isinstance(cfg, list):
                self.seqs = cfg
                self.frames = None  # per-sequence frame lists
            else:
                assert isinstance(cfg, dict)
                self.seqs = cfg["seqs"]
                self.frames = cfg["frames"]  # shared frame list across sequences

        self.dataset_length = len(self.seqs)
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.frame_num = frame_num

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

        # Select frame indices
        if self.frame_num == 'all':
            img_indexes = range(0, len(seq['frames']))
        else:
            img_indexes = range(0, self.frame_num)

        # Compute symmetric zero-padding so the image is at least (patch_h, patch_w)
        pad_height = max(0, self.patch_h - height)
        pad_width = max(0, self.patch_w - width)
        pad_size = ((0, 0),
                    (pad_height // 2, pad_height - pad_height // 2),
                    (pad_width // 2, pad_width - pad_width // 2))
        padded_height = height + pad_height
        padded_width = width + pad_width

        # Center crop origin
        y = (padded_height - self.patch_h) // 2
        x = (padded_width - self.patch_w) // 2

        video_data = []
        for img_index in img_indexes:
            # Resolve frame path from per-seq or shared frame list
            if self.frames is None:
                img_path = os.path.join(self.root_folder_path, seq_path, seq['frames'][img_index])
            else:
                img_path = os.path.join(self.root_folder_path, seq_path, self.frames[img_index])

            img = Image.open(img_path).convert("RGB")
            img = np.array(img).transpose(2, 0, 1).astype(np.uint8)  # [3, H, W]
            img = np.pad(img, pad_size, mode='constant')
            img = img[:, y:y+self.patch_h, x:x+self.patch_w]
            img = torch.as_tensor(img.astype(np.float32) / 255.0, dtype=torch.float32)
            video_data.append(img)

        video_data = torch.stack(video_data, dim=0)  # [frame_num, 3, patch_h, patch_w]
        return video_data

    def __len__(self):
        return self.dataset_length

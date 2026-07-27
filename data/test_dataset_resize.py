# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

'''
Test dataset for full-resolution video evaluation (resize variant).

Loads image sequences described by a description.json config file. Each frame
is checked against the description's height/width, then either edge-padded
(when smaller than the target patch) or resized + center-cropped (when larger),
producing tensors of shape [frame_num, 3, patch_h, patch_w] in [0, 1].

Used by test.py for benchmark evaluation on the PNG_BT709 sequences.
'''
import os
import json

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class test_dataset_resize(Dataset):
    def __init__(self, root_folder_path, patch_h, patch_w, frame_num=5):
        '''
        crop_method could be 'center', 'random'
        frame_selection could be 'random', 'fix'
        '''
        self.root_folder_path = os.path.dirname(os.path.normpath(root_folder_path))

        with open(os.path.join(root_folder_path, 'description.json')) as json_file:
            cfg = json.load(json_file)
            if isinstance(cfg, list):
                self.seqs = cfg
                self.frames = None
            else:
                assert isinstance(cfg, dict)
                self.seqs = cfg["seqs"]
                self.frames = cfg["frames"]

        self.dataset_length = len(self.seqs)
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.frame_num = frame_num

    def __getitem__(self, index):
        seq = self.seqs[index]
        height = seq['height']
        width = seq['width']
        seq_path = seq['path']

        frames = seq['frames'] if self.frames is None else self.frames
        if self.frame_num == 'all':
            img_indexes = range(len(frames))
        else:
            if not isinstance(self.frame_num, int) or self.frame_num < 1:
                raise ValueError("frame_num must be a positive integer or 'all'")
            if self.frame_num > len(frames):
                raise ValueError(
                    f"Requested {self.frame_num} frames from {seq_path}, "
                    f"but only {len(frames)} are available"
                )
            img_indexes = range(self.frame_num)

        video_data = []
        for img_index in img_indexes:
            img_path = os.path.join(self.root_folder_path, seq_path, frames[img_index])
            with Image.open(img_path) as image:
                img = image.convert("RGB")

            original_width, original_height = img.size
            assert original_height == height and original_width == width, f"Image size does not match the description.json: {img_path}, {original_height}, {original_width} vs {height}, {width}"
            if original_height <= self.patch_h and original_width <= self.patch_w:
                # padding the image to patch_h, patch_w
                # replicate padding the right and bottom borders
                pad_right = self.patch_w - original_width
                pad_bottom = self.patch_h - original_height
                img = np.array(img)
                img = np.pad(img, ((0, pad_bottom), (0, pad_right), (0, 0)), mode='edge')
                img = Image.fromarray(img)
            else:
                # 1. resize ,keep aspect ratio, 
                scale = max(self.patch_h / original_height, self.patch_w / original_width)
                new_width = int(original_width * scale)
                new_height = int(original_height * scale)
                img = img.resize((new_width, new_height), Image.BILINEAR)
                
                # 2. center crop to self.patch_h, self.patch_w
                left = (new_width - self.patch_w) // 2
                top = (new_height - self.patch_h) // 2
                right = left + self.patch_w
                bottom = top + self.patch_h
                img = img.crop((left, top, right, bottom))
            img = np.array(img).transpose(2, 0, 1).astype(np.uint8)
            img = torch.as_tensor(img.astype(np.float32) / 255.0, dtype=torch.float32)
            video_data.append(img)

        video_data = torch.stack(video_data, dim=0)
        return video_data

    def __len__(self):
        return self.dataset_length

'''
OpenVid-HD video dataset with progressive multi-resolution batch sampling.

Provides ResolutionBatchSampler for curriculum-style resolution scheduling
and ImagePaths Dataset for multi-frame video loading with augmentation.

Key tunable parameters:
  - clip_max_height: max samples per epoch (default 6000), change in
    ResolutionBatchSampler.__init__
  - Progressive resolution schedule: change the progress thresholds and
    resolution candidates in ResolutionBatchSampler.__iter__
  - ImagePaths.__init__ defaults:
      paths_txt:           path to txt file listing video paths
      random_crop:         use random crop vs center crop (default True)
      num_frames:          frames to sample per video (default 5)
      max_frame_distance:  max gap between consecutive frames (default 6)
      random_flip:         enable random horizontal flip (default True)
      frame_selection:     'random' or 'fixed' (default 'random')
'''
import torch
from torch.utils.data import Dataset
from PIL import Image
import random
import cv2
import numpy as np



class ResolutionBatchSampler:
    """
    Custom BatchSampler that assigns a shared random resolution to each batch.

    Uses a progressive schedule: earlier batches get lower resolutions,
    later batches get higher resolutions, enabling curriculum training.
    """
    def __init__(self, dataset, batch_size, drop_last=False, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.num_samples = len(dataset)
        self.clip_max_height = 6000

    def __iter__(self):
        if self.shuffle:
            indices = torch.randperm(self.num_samples).tolist()
        else:
            indices = list(range(self.num_samples))
        indices = indices[:self.clip_max_height]  # cap the number of samples per epoch

        for i in range(0, len(indices), self.batch_size):
            batch_indices = indices[i:i + self.batch_size]

            if len(batch_indices) < self.batch_size and self.drop_last:
                continue

            # Progressive resolution schedule based on training progress
            progress = i / len(indices)
            if progress < 0.2:
                batch_height = random.choice([256, 512])
                batch_width = random.choice([256, 512])
            elif progress < 0.4:
                batch_height = random.choice([512, 768])
                batch_width = random.choice([512, 768, 1024])
            elif progress < 0.6:
                batch_height = random.choice([768, 1024])
                batch_width = random.choice([768, 1024, 1280])
            elif progress < 0.8:
                batch_height = random.choice([1024, 1280])
                batch_width = random.choice([1024, 1280, 1536])
            elif progress < 0.95:
                batch_height = random.choice([1024, 1280])
                batch_width = random.choice([1536, 1792, 2048])
            else:
                batch_height = random.choice(self.dataset.height_list)
                batch_width = random.choice(self.dataset.width_list)

            # Encode resolution into each index as (index, height, width)
            batch_indices_with_resolution = [
                (idx, batch_height, batch_width) for idx in batch_indices
            ]

            yield batch_indices_with_resolution

    def __len__(self):
        if self.drop_last:
            return self.clip_max_height // self.batch_size
        else:
            return (self.clip_max_height + self.batch_size - 1) // self.batch_size




class ImagePaths(Dataset):
    """
    Video frame dataset that loads multiple frames from video files,
    applies padding/crop/flip augmentations, and returns tensors
    of shape [num_frames, 3, H, W] with values in [0, 1].
    """
    def __init__(self, paths_txt, random_crop=True, labels=None, num_frames=5, max_frame_distance=6, random_flip=True, frame_selection='random'):
        self.random_crop = random_crop
        with open(paths_txt, "r") as f:
            paths = f.read().splitlines()
        self.frame_selection = frame_selection
        self.max_frame_distance = max_frame_distance
        self.random_flip = random_flip
        self.num_frames = num_frames
        self.labels = dict() if labels is None else labels
        self.labels["file_path_"] = paths
        self._length = len(paths)
        # Candidate resolution lists
        self.height_list = [256, 512, 768, 1024, 1280]
        self.width_list = [256, 512, 768, 1024, 1280, 1536, 1792, 2048]

    def __len__(self):
        return self._length

    def preprocessor_images(self, images_list, original_height, original_width, target_height, target_width):
        """
        Preprocess a list of PIL images: optional flip, pad, crop, normalize.

        Args:
            original_height, original_width: source video dimensions.
            target_height, target_width: desired output crop size.
        Returns:
            List of float32 tensors [3, target_height, target_width] in [0, 1].
        """
        flip = False
        if self.random_flip:
            flip = random.choice([True, False])

        # Compute padding so the image is at least as large as the target
        pad_height = max(0, target_height - original_height)
        pad_width = max(0, target_width - original_width)
        pad_size = ((0, 0),
                    (pad_height // 2, pad_height - pad_height // 2),
                    (pad_width // 2, pad_width - pad_width // 2))

        padded_height = original_height + pad_height
        padded_width = original_width + pad_width

        # Compute crop origin
        if self.random_crop:
            y = random.randint(0, padded_height - target_height)
            x = random.randint(0, padded_width - target_width)
        else:
            y = (padded_height - target_height) // 2
            x = (padded_width - target_width) // 2

        video_data = []
        for img in images_list:
            if flip:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            img = np.array(img).transpose(2, 0, 1).astype(np.uint8)  # [3, H, W]
            img = np.pad(img, pad_size, mode='constant')
            img = img[:, y:y+target_height, x:x+target_width]
            img = torch.as_tensor(img.astype(np.float32) / 255.0, dtype=torch.float32)
            video_data.append(img)
        return video_data

    def _select_frame_indices(self, total_frames):
        """
        Select frame indices based on self.frame_selection mode.

        'fixed': first num_frames frames.
        'random': randomly sampled with max_frame_distance constraint;
                  if total_frames < num_frames, uses bounce-back padding.
        Returns:
            List of frame indices.
        """
        img_indexes = []
        if self.frame_selection == 'fixed':
            img_indexes = list(range(0, self.num_frames))
        elif self.frame_selection == 'random':
            if self.num_frames < total_frames:
                img_indexes = random.sample(range(0, total_frames), self.num_frames)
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
                while len(img_indexes) < self.num_frames:
                    img_indexes.append(frame_index)
                    if increasing:
                        if frame_index == total_frames - 1:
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
        return img_indexes

    def preprocess_video(self, video_path):
        """Read frames from a video file and return PIL images with dimensions."""
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

        img_indexes = self._select_frame_indices(total_frames)

        images = []
        for idx in img_indexes:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            success, frame = cap.read()
            if not success:
                raise ValueError(f"Failed to read frame {idx} from {video_path}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            images.append(image)

        cap.release()
        return images, height, width

    def preprocess_image(self, image_path, target_height, target_width):
        """Load video frames and apply preprocessing at the given target resolution."""
        images_list, original_height, original_width = self.preprocess_video(image_path)
        images = self.preprocessor_images(images_list, original_height, original_width,
                                         target_height, target_width)
        return images

    def get_data(self, index_with_resolution):
        """
        Fetch and preprocess frames.

        Args:
            index_with_resolution: tuple of (index, target_height, target_width)
                passed from ResolutionBatchSampler.
        Returns:
            Tensor of shape [num_frames, 3, target_height, target_width].
        """
        if isinstance(index_with_resolution, tuple):
            i, target_height, target_width = index_with_resolution

        images = self.preprocess_image(self.labels["file_path_"][i], target_height, target_width)
        images = torch.stack([img for img in images], dim=0)
        return images

    def __getitem__(self, index_with_resolution):
        example = self.get_data(index_with_resolution)
        return example

    def set_frame_num(self, frame_num):
        self.num_frames = frame_num

if __name__ == "__main__":
    patch_width = 2048
    patch_height = 2048
    test_dataset = ImagePaths(paths_txt="datasets/openvid_train.txt")
    batch_sampler = ResolutionBatchSampler(test_dataset, batch_size=2, drop_last=True, shuffle=True)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, num_workers=10, pin_memory=True, batch_sampler=batch_sampler)
    print(len(test_dataloader))
    for i, batch in enumerate(test_dataloader):
        print(i, batch.shape)  # (1, 5, 3, 512, 512)
        # Save all frames side by side as a single wide image
        height, width = batch.shape[3], batch.shape[4]
        img = batch[0].permute(1, 2, 0, 3).reshape(3, height, width * test_dataset.num_frames).numpy() * 255.0
        img = img.astype(np.uint8).transpose(1, 2, 0)
        print(img.shape)
        Image.fromarray(img).save(f"test_{i}.png")

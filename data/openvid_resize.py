'''
OpenVid-HD frame-pair dataset for resize-based training.

Samples two frames from each video with a fixed temporal gap,
applies optional resize, random/center crop, and shifted-crop augmentation.
Returns a dict with image1, image2 (tensors [3, H, W] in [0, 1]) and a key string.

Key tunable parameters (in ImagePaths.__init__):
  size:        target crop size in pixels (square), None to skip
  random_crop: random crop vs center crop (default False)
  augment:     enable shifted-crop augmentation (default False)
  augment_p:   probability of NOT shifting the crop (default 0.3)
  resize_p:    probability of resizing before cropping (default 0.5)
  frame_gap:   temporal gap between the two sampled frames (default 8)
'''
import torch
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image
import random
from torchvision.transforms import functional as F
from torchvision.transforms.functional import crop
from torch import nn
import cv2


def get_shifted_crop_params(img, crop_size, p=0.3):
    """
    Compute a random crop, then with probability (1-p) shift it by a small
    offset in a random direction (up/down/left/right), clamped to image bounds.

    Args:
        img: PIL Image or Tensor (C, H, W).
        crop_size: square crop side length.
        p: probability of returning the original crop WITHOUT shifting.

    Returns:
        (ori_i, ori_j, ori_h, ori_w): original crop params.
        (i, j, h, w): shifted crop params (same as original if no shift).
    """
    # Original random crop
    i, j, h, w = transforms.RandomCrop.get_params(img, output_size=(crop_size, crop_size))
    ori_i, ori_j, ori_h, ori_w = i, j, h, w

    # Get image dimensions
    if hasattr(img, 'size'):
        H_img, W_img = img.size[1], img.size[0]  # PIL: size = (W, H)
    else:
        H_img, W_img = img.shape[-2], img.shape[-1]  # Tensor: (C, H, W)

    # With probability p, skip the shift
    if random.random() > p:
        return (ori_i, ori_j, ori_h, ori_w), (i, j, h, w)

    # Shift in a random direction, clamped to image bounds
    direction = random.choice(['up', 'down', 'left', 'right'])
    shift = random.randint(5, 10)

    if direction == 'up':
        i = max(0, i - shift)
    elif direction == 'down':
        i = min(H_img - h, i + shift)
    elif direction == 'left':
        j = max(0, j - shift)
    elif direction == 'right':
        j = min(W_img - w, j + shift)

    return (ori_i, ori_j, ori_h, ori_w), (i, j, h, w)


class ResizeIfSmall(nn.Module):
    """Resize image so its shorter side is at least patch_size."""
    def __init__(self, patch_size):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, img):
        _, height, width = F.get_dimensions(img)
        if height < self.patch_size or width < self.patch_size:
            img = F.resize(img, self.patch_size)
        return img


class ImagePaths(Dataset):
    """
    Dataset that loads frame pairs from videos or image-pair paths,
    applies resize/crop/augmentation, and returns tensor pairs.
    """
    def __init__(self, paths, size=None, random_crop=False, labels=None, augment=False, augment_p=0.3, resize_p=0.5, frame_gap=8):
        self.size = size
        self.random_crop = random_crop
        self.augment = augment
        self.augment_p = augment_p
        self.resize_p = resize_p
        self.frame_gap = frame_gap
        self.labels = dict() if labels is None else labels
        self.labels["file_path_"] = paths
        self._length = len(paths)
        self.resizeif_small = ResizeIfSmall(size) if size is not None and size > 0 else None
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return self._length

    def preprocessor_images(self, image1, image2):
        """
        Apply resize, crop, and augmentation to a pair of PIL images.
        Both images share the same crop params to preserve spatial correspondence.

        Returns:
            (image1, image2): tensors of shape [3, size, size] in [0, 1].
        """
        if self.size is not None and self.size > 0:
            if self.random_crop:
                # Ensure both images are at least self.size
                img1_resized = self.resizeif_small(image1)
                img2_resized = self.resizeif_small(image2)
                # With probability resize_p, resize to exactly self.size
                if random.random() <= self.resize_p:
                    img1_resized = F.resize(img1_resized, self.size)
                    img2_resized = F.resize(img2_resized, self.size)
                if self.augment:
                    # Shifted crop: image1 gets original crop, image2 gets shifted crop
                    (ori_i, ori_j, ori_h, ori_w), (i, j, h, w) = get_shifted_crop_params(img1_resized, self.size, p=self.augment_p)
                    img1_cropped = crop(img1_resized, ori_i, ori_j, ori_h, ori_w)
                    img2_cropped = crop(img2_resized, i, j, h, w)
                else:
                    # Same random crop for both images
                    i, j, h, w = transforms.RandomCrop.get_params(img1_resized, output_size=(self.size, self.size))
                    img1_cropped = crop(img1_resized, i, j, h, w)
                    img2_cropped = crop(img2_resized, i, j, h, w)

                image1 = self.to_tensor(img1_cropped)
                image2 = self.to_tensor(img2_cropped)
            else:
                # Deterministic: resize if needed, then center crop
                img1_resized = self.resizeif_small(image1)
                img2_resized = self.resizeif_small(image2)
                if random.random() <= self.resize_p:
                    img1_resized = F.resize(img1_resized, self.size)
                    img2_resized = F.resize(img2_resized, self.size)
                img1_cropped = F.center_crop(img1_resized, self.size)
                img2_cropped = F.center_crop(img2_resized, self.size)
                image1 = self.to_tensor(img1_cropped)
                image2 = self.to_tensor(img2_cropped)
        else:
            pass
        return image1, image2

    def preprocess_video(self, video_path):
        """
        Sample two frames separated by self.frame_gap from a video file.

        Returns:
            (image1, image2): PIL RGB images.
            fname: identifier string "videoname_idx1_idx2".
        """
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= self.frame_gap:
            # Not enough frames; use first and last
            idx1, idx2 = 0, total_frames - 1
        else:
            max_start = total_frames - self.frame_gap - 1
            idx1 = random.randint(0, max_start)
            idx2 = idx1 + self.frame_gap - 1

        # Read both frames
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx1)
        success1, frame1 = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx2)
        success2, frame2 = cap.read()
        cap.release()

        if not (success1 and success2):
            raise ValueError(f"Failed to read frames {idx1} and {idx2} from {video_path}")

        # BGR -> RGB -> PIL
        image1 = Image.fromarray(cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB))
        image2 = Image.fromarray(cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB))

        video_name = video_path.split("/")[-1].split(".")[0]
        fname = f"{video_name}_{idx1}_{idx2}"
        return image1, image2, fname

    def preprocess_image(self, image_path):
        """
        Load a frame pair from either a .mp4 video or a space-separated
        pair of image paths, then apply preprocessing.

        Returns:
            (image1, image2): preprocessed tensors.
            fname: identifier string.
        """
        if image_path.endswith(".mp4"):
            image1, image2, fname = self.preprocess_video(image_path)
        else:
            # Expect "path1 path2" format
            image1_path, image2_path = image_path.split(" ")
            obj_name = image1_path.split("/")[-2]
            idx = image1_path.split("/")[-1].split(".")[0]
            idx_2 = image2_path.split("/")[-1].split(".")[0]
            fname = f"{obj_name}_{idx}_{idx_2}"
            image1 = Image.open(image1_path).convert("RGB")
            image2 = Image.open(image2_path).convert("RGB")
        image1, image2 = self.preprocessor_images(image1, image2)
        return image1, image2, fname

    def get_data(self, i):
        """Return a dict with image1, image2 tensors and metadata."""
        example = dict()
        image1, image2, fname = self.preprocess_image(self.labels["file_path_"][i])
        example["image1"] = image1
        example["image2"] = image2
        example["__key__"] = fname
        for k in self.labels:
            example[k] = self.labels[k][i]
        return example

    def __getitem__(self, i):
        example = self.get_data(i)
        return example


class CustomBase(Dataset):
    """Base dataset wrapper that delegates to self.data."""
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.data = None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        example = self.data[i]
        return example


class openvid_resize_Train(CustomBase):
    """Training split: random crop + shifted-crop augmentation enabled."""
    def __init__(self, size, training_images_list_file):
        super().__init__()
        with open(training_images_list_file, "r") as f:
            paths = f.read().splitlines()
        self.data = ImagePaths(paths=paths, size=size, random_crop=True, augment=True, augment_p=0.3, resize_p=1.0, frame_gap=8)


class openvid_resize_Test(CustomBase):
    """Test split: center crop, no augmentation."""
    def __init__(self, size, test_images_list_file):
        super().__init__()
        with open(test_images_list_file, "r") as f:
            paths = f.read().splitlines()
        self.data = ImagePaths(paths=paths, size=size, random_crop=False, resize_p=1.0, frame_gap=8)


if __name__ == "__main__":
    test_dataset = openvid_resize_Test(size=256, test_images_list_file="datasets/videos_test_resize_sample_gap8.txt")
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    for i, batch in enumerate(test_dataloader):
        print(batch["image1"].shape, batch["image2"].shape, batch["__key__"])
        print(batch["image1"].mean(), batch["image2"].mean())
        if i > 10:
            break
    print("Test dataset length:", len(test_dataset))

    train_dataset = openvid_resize_Train(size=256, training_images_list_file="datasets/openvid_train.txt")
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    for i, batch in enumerate(train_dataloader):
        print(batch["image1"].shape, batch["image2"].shape, batch["__key__"])
        print(batch["image1"].mean(), batch["image2"].mean())
        if i > 10:
            break
    print("Train dataset length:", len(train_dataset))

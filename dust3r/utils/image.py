# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# utilitary functions about images (loading/converting...)
# --------------------------------------------------------
import os
import torch
import subprocess
import numpy as np
import PIL.Image
from glob import glob
from pathlib import Path
from PIL.ImageOps import exif_transpose
import torchvision.transforms as tvf
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2  # noqa

try:
    from pillow_heif import register_heif_opener  # noqa
    register_heif_opener()
    heif_support_enabled = True
except ImportError:
    heif_support_enabled = False

ImgNorm = tvf.Compose([tvf.ToTensor(), tvf.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


def img_to_arr( img ):
    if isinstance(img, str):
        img = imread_cv2(img)
    return img

def imread_cv2(path, options=cv2.IMREAD_COLOR):
    """ Open an image or a depthmap with opencv-python.
    """
    if path.endswith(('.exr', 'EXR')):
        options = cv2.IMREAD_ANYDEPTH
    img = cv2.imread(path, options)
    if img is None:
        raise IOError(f'Could not load image={path} with {options=}')
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def rgb(ftensor, true_shape=None):
    if isinstance(ftensor, list):
        return [rgb(x, true_shape=true_shape) for x in ftensor]
    if isinstance(ftensor, torch.Tensor):
        ftensor = ftensor.detach().cpu().numpy()  # H,W,3
    if ftensor.ndim == 3 and ftensor.shape[0] == 3:
        ftensor = ftensor.transpose(1, 2, 0)
    elif ftensor.ndim == 4 and ftensor.shape[1] == 3:
        ftensor = ftensor.transpose(0, 2, 3, 1)
    if true_shape is not None:
        H, W = true_shape
        ftensor = ftensor[:H, :W]
    if ftensor.dtype == np.uint8:
        img = np.float32(ftensor) / 255
    else:
        img = (ftensor * 0.5) + 0.5
    return img.clip(min=0, max=1)


def extract_frames_from_video(video_path: Path, images_dir: Path):
    # assert images_dir.exists()
    if not images_dir.exists():
        images_dir.mkdir(parents=True)
    # video_path = input_dir / 'images.mp4'

    # Extract frames.
    frames_format = 'out-%012d.jpg'
    cmd = [
        'ffmpeg',
        '-hide_banner', '-loglevel', 'warning', '-nostats',
        '-i', video_path.as_posix(),
        '-vsync', '0',
        '-qmin', '1',
        '-q:v', '1',
        (images_dir / frames_format).as_posix(),
    ]
    subprocess.run(cmd, check=True)

    # Extract timestamps.
    cmd = [
        'ffprobe',
        '-hide_banner', '-loglevel', 'warning',
        '-f', 'lavfi',
        '-i', f'movie={video_path.as_posix()}',
        '-show_entries', 'frame=pkt_pts',
        '-of', 'csv=p=0',
    ]
    result = subprocess.run(cmd,
                            check=True,
                            capture_output=True,
                            text=True)
    # Convert list of newline separated chars to list of strings.
    timestamps = ''.join(result.stdout).split()

    # Extract time origin (timestamp of the first pose).
    # poses = read_csv(input_dir / 'poses.txt')
    # assert len(poses) == len(timestamps)
    # time_origin = int(poses[0][0])

    # Rename all image data.
    for idx, timestamp in enumerate(timestamps):
        image_path = images_dir / (frames_format % (idx + 1))
        output_path = images_dir / (str(int(timestamp)) + '.jpg')
        image_path.rename(output_path)


def sampler(images_dir: Path, vid_path: Path, interval: int):
    images_list = list(images_dir.iterdir())
    images_list.sort()
    images_list.remove(vid_path)
    for idx, image_path in enumerate(images_list):
        if idx % interval != 0:
            os.remove(image_path)



def _resize_pil_image(img, long_edge_size):
    S = max(img.size)
    if S > long_edge_size:
        interp = PIL.Image.LANCZOS
    elif S <= long_edge_size:
        interp = PIL.Image.BICUBIC
    new_size = tuple(int(round(x*long_edge_size/S)) for x in img.size)
    return img.resize(new_size, interp)


def load_images(folder_or_list, size, square_ok=False, verbose=True, interval=30):
    """ open and convert all images in a list or folder to proper input format for DUSt3R
    """
    if isinstance(folder_or_list, str):
        if verbose:
            print(f'>> Loading images from {folder_or_list}')
        root, folder_content = folder_or_list, sorted(os.listdir(folder_or_list))
        # detect video file in folder_content
        if len(folder_content) == 1 and folder_content[0].lower().endswith(('.mp4', '.avi', '.mov')):
            if verbose:
                print(f'>> Detected video file {folder_content[0]}, extracting frames')
            extract_frames_from_video(Path(os.path.join(root, folder_content[0])), root)
            sampler(Path(root), Path(os.path.join(root, folder_content[0])), interval)
            folder_content = glob(os.path.join(root, '*.jpg'))
            folder_content.sort()

    elif isinstance(folder_or_list, list):
        if verbose:
            print(f'>> Loading a list of {len(folder_or_list)} images')
        root, folder_content = '', folder_or_list
        # detect video file in folder_content
        if len(folder_content) == 1 and folder_content[0].lower().endswith(('.mp4', '.avi', '.mov')):
            if verbose:
                print(f'>> Detected video file {folder_content[0]}, extracting frames')
            root = os.path.dirname(folder_content[0])
            extract_frames_from_video(Path(os.path.join(root, folder_content[0])), Path(root))
            sampler(Path(root), Path(os.path.join(root, folder_content[0])), interval)
            folder_content = glob(os.path.join(root, '*.jpg'))
            folder_content.sort()
    else:
        raise ValueError(f'bad {folder_or_list=} ({type(folder_or_list)})')

    supported_images_extensions = ['.jpg', '.jpeg', '.png']
    if heif_support_enabled:
        supported_images_extensions += ['.heic', '.heif']
    supported_images_extensions = tuple(supported_images_extensions)

    # resized dir
    # resized_dir = os.path.join(image_dir, os.pardir, 'images_resized')
    # if not os.path.exists(resized_dir):
    #     os.makedirs(resized_dir)
    imgs = []
    for path in folder_content:
        if not path.lower().endswith(supported_images_extensions):
            continue
        img = exif_transpose(PIL.Image.open(os.path.join(root, path))).convert('RGB')
        W1, H1 = img.size
        if size == 224:
            # resize short side to 224 (then crop)
            img = _resize_pil_image(img, round(size * max(W1/H1, H1/W1)))
        else:
            # resize long side to 512
            img = _resize_pil_image(img, size)
        W, H = img.size
        cx, cy = W//2, H//2
        if size == 224:
            half = min(cx, cy)
            img = img.crop((cx-half, cy-half, cx+half, cy+half))
        else:
            halfw, halfh = ((2*cx)//16)*8, ((2*cy)//16)*8
            if not (square_ok) and W == H:
                halfh = 3*halfw/4
            img = img.crop((cx-halfw, cy-halfh, cx+halfw, cy+halfh))
        W2, H2 = img.size
        if verbose:
            print(f' - adding {path} with resolution {W1}x{H1} --> {W2}x{H2}')
        # save resized img
        # img.save(os.path.join(resized_dir, os.path.basename(path)))
        imgs.append(dict(img=ImgNorm(img)[None], true_shape=np.int32(
            [img.size[::-1]]), orig_shape=np.int32([[H1, W1]]), idx=len(imgs), instance=str(len(imgs)), impath=path))

    assert imgs, 'no images foud at '+root
    if verbose:
        print(f' (Found {len(imgs)} images)')
    return imgs

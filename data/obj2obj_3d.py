import os
from os.path import join as opj
import torch
import random
import numpy as np
from PIL import Image
from torch.utils import data
from torchvision import transforms
import torchvision.transforms.functional as TF

import pickle
from models.clip import clip
import h5py as h5

def load_clip_to_cpu(backbone_name):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict())

    return model

class TrainData(data.Dataset):
    def __init__(self, data_root, divide, num_sample_points=1024*5, mode='train'):

        self.train_path = None
        self.test_path = data_root

        self.train_list = sorted(os.listdir(self.train_path))
        self.test_list = sorted(os.listdir(self.test_path))

        # self.test_list = [test_file for test_file in self.test_list if '01' not in test_file]
        self.num_sample_points = num_sample_points
        self.mode = mode
        if self.mode == 'train':
            self.num_samples = len(self.train_list)
        elif self.mode == 'test':
            self.num_samples = len(self.test_list)
            
    def _test_getitem__(self, item):
        data_file = self.test_list[item]
        with h5.File(os.path.join(self.test_path, data_file)) as f:
            src_obj_pcd = f['src_obj_pcd'][:]
            src_obj_feat = f['src_obj_feat'][:]
            src_obj_aff = f['src_obj_aff'][:]

            tgt_obj_pcd = f['tgt_obj_pcd'][:]
            tgt_obj_feat = f['tgt_obj_feat'][:]
            tgt_obj_aff = f['tgt_obj_aff'][:]


        

        src_obj_pcd, src_obj_indices = self.augment_point_cloud(src_obj_pcd, noise_level=0)
        tgt_obj_pcd, tgt_obj_indices = self.augment_point_cloud(tgt_obj_pcd, noise_level=0)

        return {
            "src_obj_pcd": torch.from_numpy(src_obj_pcd).float(),
            "src_obj_feat": torch.from_numpy(src_obj_feat[src_obj_indices]).float(),
            "src_obj_aff": torch.from_numpy(src_obj_aff[src_obj_indices]).float(),
            "tgt_obj_pcd": torch.from_numpy(tgt_obj_pcd).float(),
            "tgt_obj_feat": torch.from_numpy(tgt_obj_feat[tgt_obj_indices]).float(),
            "tgt_obj_aff": torch.from_numpy(tgt_obj_aff[tgt_obj_indices]).float() 
        }



    def augment_point_cloud(
        self,
        points, 
        sampling_method='random',
        noise_level=0.005,
        noise_type='gaussian',
        normalize=True
    ):
        
        if not isinstance(points, np.ndarray):
            try:
                points = np.asarray(points)
            except:
                raise TypeError("Input point cloud must be a numpy array or a type convertible to numpy array")
        
        if points.shape[1] != 3:
            raise ValueError(f"Point cloud must have shape (N,3), current shape is {points.shape}")

        # Copy original point cloud to avoid modifying original data
        point_cloud = points.copy()
        # Step 1: Sampling
        if self.num_sample_points > points.shape[0]:
            print(f"Warning: Requested sample size ({self.num_sample_points}) is larger than original point cloud size ({points.shape[0]}), upsampling will be performed")
        point_cloud, indices = self.sample_points(point_cloud, method=sampling_method)

        # Step 2: Calculate point cloud size to determine noise amplitude
        if noise_level > 0:
            # Calculate bounding box diagonal length
            bbox_min = np.min(point_cloud, axis=0)
            bbox_max = np.max(point_cloud, axis=0)
            diagonal_length = np.linalg.norm(bbox_max - bbox_min)

            # Calculate noise amplitude
            noise_amplitude = diagonal_length * noise_level

            # Add noise
            point_cloud = self.add_noise(point_cloud, amplitude=noise_amplitude, noise_type=noise_type)

        # Step 3: Normalize to [-1,1]
        if normalize:
            point_cloud = self.normalize_point_cloud(point_cloud)
        
        return point_cloud, indices

    def sample_points(self, points, method='random'):

        n_points = points.shape[0]

        # If the required number of samples equals the point cloud size, return directly
        if self.num_sample_points == n_points:
            return points

        if self.num_sample_points < n_points:  # Downsampling
            indices = np.random.choice(n_points, self.num_sample_points, replace=False)
            return points[indices], indices
        else:  # Upsampling
            indices = np.random.choice(n_points, self.num_sample_points, replace=True)
            return points[indices], indices

    def add_noise(self, points, amplitude, noise_type='gaussian'):
        n_points, n_dims = points.shape
        noisy_points = points.copy()

        if noise_type == 'gaussian':
            # Gaussian noise
            noise = np.random.normal(0, amplitude, (n_points, n_dims))
        elif noise_type == 'uniform':
            # Uniform noise
            noise = np.random.uniform(-amplitude, amplitude, (n_points, n_dims))
        elif noise_type == 'laplacian':
            # Laplacian noise
            noise = np.random.laplace(0, amplitude/np.sqrt(2), (n_points, n_dims))
        else:
            raise ValueError(f"Unsupported noise type: {noise_type}, please use 'gaussian', 'uniform', or 'laplacian'")

        noisy_points += noise
        return noisy_points

    def normalize_point_cloud(self, points, radius=1.0, center_first=True):
        """
        Normalize a point cloud so all points lie within a circle of specified radius.
        
        Args:
            points: Input point cloud of shape (N, D)
            radius: Target radius of the circle
            center_first: Whether to center the point cloud before scaling
            
        Returns:
            normalized_points: The normalized point cloud
        """
        # Make a copy to avoid modifying original data
        normalized_points = points.copy()
        
        # Center the point cloud if requested
        if center_first:
            centroid = np.mean(points, axis=0)
            normalized_points = normalized_points - centroid
        
        # Calculate distances from center for each point
        distances = np.sqrt(np.sum(normalized_points**2, axis=1))
        
        # Find the maximum distance
        max_distance = np.max(distances)
        
        # If max_distance is too small, avoid division by zero
        if max_distance < 1e-10:
            return normalized_points
        
        # Scale all points uniformly so the furthest point has distance = radius
        scale_factor = radius / max_distance
        normalized_points = normalized_points * scale_factor
        
        return normalized_points

    def __getitem__(self, item):

        if self.mode == 'test':
            return self._test_getitem__(item)

        data_file = self.train_list[item]

        with h5.File(os.path.join(self.train_path, data_file)) as f:
            src_obj_pcd = f['src_obj_pcd'][:]
            src_obj_feat = f['src_obj_feat'][:]
            src_obj_aff = f['src_obj_aff'][:]

            tgt_obj_pcd = f['tgt_obj_pcd'][:]
            tgt_obj_feat = f['tgt_obj_feat'][:]
            tgt_obj_aff = f['tgt_obj_aff'][:]

            prompt = f["affordance"][()].decode('utf-8')

        src_obj_pcd, src_obj_indices = self.augment_point_cloud(src_obj_pcd)
        tgt_obj_pcd, tgt_obj_indices = self.augment_point_cloud(tgt_obj_pcd)

        src_obj_aff, src_obj_feat = src_obj_aff[src_obj_indices], src_obj_feat[src_obj_indices]
        tgt_obj_aff, tgt_obj_feat = tgt_obj_aff[tgt_obj_indices], tgt_obj_feat[tgt_obj_indices]

        full_src_ann, full_tgt_ann = np.zeros((src_obj_pcd.shape[0], 7)), np.zeros((src_obj_aff.shape[0], 7))
        if prompt == "cut":
            
            full_src_ann[:, 0] = src_obj_aff
            full_tgt_ann[:, 0] = tgt_obj_aff
        elif prompt == "hang":
            full_src_ann[:, 1] = src_obj_aff
            full_tgt_ann[:, 1] = tgt_obj_aff
        elif prompt == "insert":
            full_src_ann[:, 2] = src_obj_aff
            full_tgt_ann[:, 2] = tgt_obj_aff
        elif prompt == "press":
            full_src_ann[:, 3] = src_obj_aff
            full_tgt_ann[:, 3] = tgt_obj_aff
        elif prompt == "place":
            
            full_src_ann[:, 4] = src_obj_aff
            full_tgt_ann[:, 4] = tgt_obj_aff
        elif prompt == 'plug in':
            full_src_ann[:, 5] = src_obj_aff
            full_tgt_ann[:, 5] = tgt_obj_aff
        elif prompt == 'pour':
            full_src_ann[:, 6] = src_obj_aff
            full_tgt_ann[:, 6] = tgt_obj_aff
        else:
            print(prompt)
            assert 1 == 0, "Unsupported affordance"
        

        return {
            "src_obj_pcd": torch.from_numpy(src_obj_pcd).float(),
            "src_obj_feat": torch.from_numpy(src_obj_feat).float(),
            "src_obj_aff": torch.from_numpy(src_obj_aff).float(),
            "tgt_obj_pcd": torch.from_numpy(tgt_obj_pcd).float(),
            "tgt_obj_feat": torch.from_numpy(tgt_obj_feat).float(),
            "tgt_obj_aff": torch.from_numpy(tgt_obj_aff).float() 
        }


    def transform(self, img, mask):
        resize = transforms.Resize(size=(self.resize_size, self.resize_size), antialias=None)
        img, mask = resize(img), resize(mask)

        i, j, h, w = transforms.RandomCrop.get_params(
            img, output_size=(self.crop_size, self.crop_size))
        img = TF.crop(img, i, j, h, w)
        mask = TF.crop(mask, i, j, h, w)

        if random.random() > 0.5:
            img = TF.hflip(img)
            mask = TF.hflip(mask)

        img = TF.to_tensor(img)
        img = TF.normalize(img, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        return img, mask

    def __len__(self):
        return self.num_samples



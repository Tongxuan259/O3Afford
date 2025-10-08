# https://github.com/baaivision/Uni3D/blob/main/models/point_encoder.py
from typing import Union

import torch
from torch import nn
from torch.nn import functional as F

import pointnet2_ops.pointnet2_utils as pointnet2_utils



def fps(points: torch.Tensor, num_samples: int):
    """A wrapper of farthest point sampling (FPS).

    Args:
        points: [B, N, 3]. Input point clouds.
        num_samples: int. The number of points to sample.

    Returns:
        torch.Tensor: [B, num_samples, 3]. Sampled points.
    """
    idx = pointnet2_utils.furthest_point_sample(points, num_samples)
    sampled_points = pointnet2_utils.gather_operation(
                        points.transpose(1, 2).contiguous(), 
                        idx
                    ).transpose(1, 2).contiguous()
    return sampled_points


def knn_points(
    query: torch.Tensor,
    key: torch.Tensor,
    k: int,
    sorted: bool = False,
    transpose: bool = False,
):
    """Compute k nearest neighbors.

    Args:
        query: [B, N1, D], query points. [B, D, N1] if @transpose is True.
        key:  [B, N2, D], key points. [B, D, N2] if @transpose is True.
        k: the number of nearest neighbors.
        sorted: whether to sort the results
        transpose: whether to transpose the last two dimensions.

    Returns:
        torch.Tensor: [B, N1, K], distances to the k nearest neighbors in the key.
        torch.Tensor: [B, N1, K], indices of the k nearest neighbors in the key.
    """
    if transpose:
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
    # Compute pairwise distances, [B, N1, N2]
    distance = torch.cdist(query, key)
    if k == 1:
        knn_dist, knn_ind = torch.min(distance, dim=2, keepdim=True)
    else:
        knn_dist, knn_ind = torch.topk(distance, k, dim=2, largest=False, sorted=sorted)
    return knn_dist, knn_ind


class KNNGrouper(nn.Module):
    """Group points into patches using KNN."""
    def __init__(self, num_patches: int, patch_size: int, centralize_features=True):
        super().__init__()
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.centralize_features = centralize_features
        
    def forward(self, coords: torch.Tensor, features: torch.Tensor):
        """
        Args:
            coords: [B, N, 3] coordinates
            features: [B, N, C] features
            
        Returns:
            dict containing:
                - features: [B, num_patches, patch_size, C+3]
                - centers: [B, num_patches, 3]
        """
        batch_size = coords.shape[0]
        
        # Sample centers using FPS
        center_coords = fps(coords, self.num_patches)  # [B, num_patches, 3]
        
        # Find KNN for each center
        dist, idx = knn_points(
            center_coords,  # [B, num_patches, 3]
            coords,        # [B, N, 3]
            k=self.patch_size
        )  # idx: [B, num_patches, K]
        
        # Gather patch features
        # First gather coordinates
        patch_coords = torch.gather(
            coords.unsqueeze(1).expand(-1, self.num_patches, -1, -1),
            dim=2,
            index=idx.unsqueeze(-1).expand(-1, -1, -1, 3)
        )  # [B, num_patches, K, 3]
        
        patch_coords_original = torch.gather(
            coords.unsqueeze(1).expand(-1, self.num_patches, -1, -1),
            dim=2,
            index=idx.unsqueeze(-1).expand(-1, -1, -1, 3)
        )  # [B, num_patches, K, 3]


        # Then gather features
        patch_features = torch.gather(
            features.unsqueeze(1).expand(-1, self.num_patches, -1, -1),
            dim=2,
            index=idx.unsqueeze(-1).expand(-1, -1, -1, features.shape[-1])
        )  # [B, num_patches, K, C]
        
        if self.centralize_features:
            # Centralize coordinates
            patch_coords = patch_coords - center_coords.unsqueeze(2)
        
        # Concatenate coordinates and features
        patch_features = torch.cat([patch_coords, patch_features], dim=-1)
        
        return {
            "features": patch_features,  # [B, num_patches, K, C+3]
            "centers": center_coords,    # [B, num_patches, 3],
            "orig_patch_coord": patch_coords_original
        }


class PatchEncoder(nn.Module):
    """Encode point patches following the PointNet structure for segmentation."""

    def __init__(self, in_channels, out_channels, hidden_dims: list[int]):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.conv1 = nn.Sequential(
            nn.Linear(in_channels, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.GELU(),
            nn.Linear(hidden_dims[0], hidden_dims[0]),
        )
        self.conv2 = nn.Sequential(
            nn.Linear(hidden_dims[0] * 2, hidden_dims[1]),
            nn.LayerNorm(hidden_dims[1]),
            nn.GELU(),
            nn.Linear(hidden_dims[1], out_channels),
        )

    def forward(self, point_patches: torch.Tensor):
        # point_patches: [B, L, K, C_in]
        x = self.conv1(point_patches)
        y = torch.max(x, dim=-2, keepdim=True).values
        x = torch.cat([y.expand_as(x), x], dim=-1)
        x = self.conv2(x)  # [B, L, K, C_out]
        y = torch.max(x, dim=-2).values  # [B, L, C_out]
        return y


def get_3d_sincos_pos_embed(embed_dim, patch_centers, scale=1.0):
    """
    Generate fixed 3D sinusoidal positional embeddings for patches based on their center positions.
    
    Args:
    - embed_dim (int): Dimension of the embedding vector. Must be divisible by 6.
    - patch_centers (torch.Tensor): Center points for each patch, shape [B, N_patches, 3] 
      where B is batch size and N_patches is number of patches.
    - scale (float): Scaling factor for the embeddings.
    
    Returns:
    - torch.Tensor: Positional embeddings of shape [B, N_patches, embed_dim]
    """
    batch_size, num_patches, _ = patch_centers.shape
    
    # 对每个batch单独处理
    pos_embed = []
    for b in range(batch_size):
        # 取出当前batch的centers
        centers = patch_centers[b]  # [N_patches, 3]
        
        # Normalize patch centers for this batch
        centers = centers - centers.mean(dim=0)
        scale = centers.norm(dim=1).max()
        centers = centers / scale
        
        # Generate positional embeddings using sine and cosine
        batch_embed = torch.zeros((num_patches, embed_dim), device=patch_centers.device)
        div_term = torch.exp(torch.arange(0, embed_dim, 6, device=patch_centers.device) * 
                           -(torch.log(torch.tensor(10000.0)) / embed_dim))
        
        for i in range(0, embed_dim, 6):
            import pdb; pdb.set_trace()
            batch_embed[:, i:i+3] = torch.sin(centers * div_term[i // 6])
            batch_embed[:, i+3:i+6] = torch.cos(centers * div_term[i // 6])
            
        pos_embed.append(batch_embed)
    
    # Stack all batch embeddings
    pos_embed = torch.stack(pos_embed, dim=0)  # [B, N_patches, embed_dim]
    return pos_embed

class PointCloudEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 1024,
        out_channels: int = 512,
        num_patches: int = 256,
        patch_size: int = 64,
        hidden_dim: list[int] = [784, 512],
    ):
        super().__init__()
        
        # Patch embedding
        self.patch_grouper = KNNGrouper(num_patches, patch_size)
        self.patch_encoder = PatchEncoder(
            in_channels=3 + in_channels,
            out_channels=out_channels,
            hidden_dims=hidden_dim
        )
        self.out_channels = out_channels
        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128), nn.GELU(), nn.Linear(128, self.out_channels)
        )

    def forward(self, coords: torch.Tensor, features: torch.Tensor):
        """
        Args:
            coords: [B, N, 3] point coordinates
            features: [B, N, C] point features
            
        Returns:
            torch.Tensor: [B, num_patches, out_channels] encoded features
            dict: containing intermediate results
        """
        # Group points into patches
        patches = self.patch_grouper(coords, features)
        patch_features = patches["features"]  # [B, num_patches, K, C+3]
        centers = patches["centers"]  # [B, num_patches, 3]
        patch_embed = self.patch_encoder(patch_features)
        position_embed = self.pos_embed(centers)
        patch_embed += position_embed
        
        return patch_embed, centers


########### ablation of the model ################
class MinimalAblatedPatchEncoder(nn.Module):
    """Even more minimal version - just pooling without any learnable parameters."""
    
    def __init__(self, in_channels, out_channels, pooling_type: str = "max"):
        super().__init__()
        self.pooling_type = pooling_type
        
        # Only add dimension adjustment if needed
        if pooling_type == "both":
            input_dim = in_channels * 2
        else:
            input_dim = in_channels
            
        # Simple dimension adapter (no hidden layers)
        if input_dim != out_channels:
            self.dim_adapter = nn.Linear(input_dim, out_channels)
        else:
            self.dim_adapter = nn.Identity()

    def forward(self, point_patches: torch.Tensor):
        """
        Args:
            point_patches: [B, L, K, C_in]
            
        Returns:
            torch.Tensor: [B, L, C_out]
        """
        if self.pooling_type == "max":
            pooled = torch.max(point_patches, dim=-2).values
        elif self.pooling_type == "mean":
            pooled = torch.mean(point_patches, dim=-2)
        elif self.pooling_type == "both":
            max_pooled = torch.max(point_patches, dim=-2).values
            mean_pooled = torch.mean(point_patches, dim=-2)
            pooled = torch.cat([max_pooled, mean_pooled], dim=-1)
        
        return self.dim_adapter(pooled)


class MinimalAblatedPointCloudEncoder(nn.Module):
    """Minimal ablated version with the least learnable parameters."""
    
    def __init__(
        self,
        in_channels: int = 1024,
        out_channels: int = 512,
        num_patches: int = 256,
        patch_size: int = 64,
        pooling_type: str = "max",
    ):
        super().__init__()
        
        self.patch_grouper = KNNGrouper(num_patches, patch_size)
        self.patch_encoder = MinimalAblatedPatchEncoder(
            in_channels=3 + in_channels,
            out_channels=out_channels,
            pooling_type=pooling_type
        )
        self.out_channels = out_channels
        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128), 
            nn.GELU(), 
            nn.Linear(128, self.out_channels)
        )

    def forward(self, coords: torch.Tensor, features: torch.Tensor):
        patches = self.patch_grouper(coords, features)
        patch_features = patches["features"]
        centers = patches["centers"]
        
        patch_embed = self.patch_encoder(patch_features)
        position_embed = self.pos_embed(centers)
        patch_embed += position_embed
        
        return patch_embed, centers
#############################################

def compute_interp_weights(query: torch.Tensor, key: torch.Tensor, k=3, eps=1e-8):
    """Compute interpolation weights for each query point.

    Args:
        query: [B, Nq, 3]. Query points.
        key: [B, Nk, 3]. Key points.
        k: int. The number of nearest neighbors.
        eps: float. A small value to avoid division by zero.

    Returns:
        torch.Tensor: [B, Nq, K], indices of the k nearest neighbors in the key.
        torch.Tensor: [B, Nq, K], interpolation weights.
    """
    dist, idx = knn_points(query, key, k)
    inv_dist = 1.0 / torch.clamp(dist.square(), min=eps)
    normalizer = torch.sum(inv_dist, dim=2, keepdim=True)
    weight = inv_dist / normalizer  # [B, Nq, K]
    return idx, weight

def interpolate_features(x: torch.Tensor, index: torch.Tensor, weight: torch.Tensor):
    """
    Interpolates features based on the given index and weight.

    Args:
        x (torch.Tensor): The input tensor of shape (batch_size, num_keys, num_features).
        index (torch.Tensor): The index tensor of shape (batch_size, num_queries, K).
        weight (torch.Tensor): The weight tensor of shape (batch_size, num_queries, K).

    Returns:
        torch.Tensor: The interpolated features tensor of shape (batch_size, num_queries, num_features).
    """
    B, Nq, K = index.shape
    batch_offset = torch.arange(B, device=x.device).reshape(-1, 1, 1) * x.shape[1]
    index_flat = (index + batch_offset).flatten()  # [B*Nq*K]
    _x = x.flatten(0, 1)[index_flat].reshape(B, Nq, K, x.shape[-1])
    return (_x * weight.unsqueeze(-1)).sum(-2)
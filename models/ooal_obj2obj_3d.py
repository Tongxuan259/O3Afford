import torch
import torch.nn as nn
import torch.nn.functional as F

from models.clip import clip
from models.coop import TextEncoder, PromptLearner
from models.pc_common import *
def get_one_hot_type_embedding(n_dim):
    type_emb = nn.Parameter(
        torch.zeros(2, n_dim),  # [2, n_dim]
        requires_grad=False
    )
    type_emb[0] = torch.ones(n_dim) * 1  # First type: all 1s
    type_emb[1] = torch.ones(n_dim) * -1  # Second type: all -1s

    return type_emb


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

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super(Mlp, self).__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Net(nn.Module):
    def __init__(self, args, input_dim, out_dim, dino_pretrained='dinov2_vitb14', dropout=0.1):
        super().__init__()
        self.dino_pretrained = dino_pretrained
        self.input_dim = input_dim
        self.out_dim = out_dim
        self.class_names = args.class_names
        self.num_aff = len(self.class_names)
        self.pc_encoder = PointCloudEncoder(
            in_channels=1024,
            out_channels=512,
            num_patches=256,
            patch_size=64,
            hidden_dim=[784, 512]
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=512,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )

        clip_model = load_clip_to_cpu('ViT-B/16').float()
        classnames = [a.replace('_', ' ')for a in self.class_names]
        self.prompt_learner = PromptLearner(classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.aff_text_encoder = TextEncoder(clip_model)

        self.proj_out =  nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

        type_embedding = get_one_hot_type_embedding(out_dim)
        self.register_buffer("type_embedding", type_embedding)


    def forward(self, input):
        src_obj_pcd = input['src_obj_pcd']
        src_obj_feat = input['src_obj_feat']
        src_obj_aff = input['src_obj_aff']

        tgt_obj_pcd = input['tgt_obj_pcd']
        tgt_obj_feat = input['tgt_obj_feat']
        tgt_obj_aff = input['tgt_obj_aff']
        b, _, _ = src_obj_pcd.shape

        obj_pcs = torch.concat([src_obj_pcd, tgt_obj_pcd], dim=0)
        obj_feats = torch.concat([src_obj_feat, tgt_obj_feat], dim=0)

        obj_pcs_feats, obj_pcs_centers = self.pc_encoder(obj_pcs, obj_feats)
        per_obj_tokens = obj_pcs_feats.shape[1]

        dino_dense = obj_pcs_feats.reshape(b, -1, obj_pcs_feats.shape[-1])
        type_embedding = self.type_embedding.unsqueeze(0).repeat_interleave(per_obj_tokens, dim=1)

        dino_dense += type_embedding

        obj1_feat = dino_dense[:, :per_obj_tokens]
        obj2_feat = dino_dense[:, per_obj_tokens:]
        attn_output1, _ = self.cross_attention(
            query=obj1_feat,
            key=obj2_feat,
            value=obj2_feat
        )

        attn_output2, _ = self.cross_attention(
            query=obj2_feat,
            key=obj1_feat,
            value=obj1_feat
        )

        # Feature fusion: merge bidirectional attention results with residual connection
        obj1_final = obj1_feat + attn_output1
        obj2_final = obj2_feat + attn_output2


        with torch.no_grad():
            obj1_interp_idx, obj1_interp_weight = compute_interp_weights(src_obj_pcd, obj_pcs_centers[0:1])
            obj2_interp_idx, obj2_interp_weight = compute_interp_weights(tgt_obj_pcd, obj_pcs_centers[1:])
        
        src_obj_interp_embed = interpolate_features(obj1_final, obj1_interp_idx, obj1_interp_weight)
        tgt_obj_interp_embed = interpolate_features(obj2_final, obj2_interp_idx, obj2_interp_weight)

        pred = self.proj_out(
            torch.cat([src_obj_interp_embed, tgt_obj_interp_embed], dim=0)
        ).squeeze()
        pred = torch.sigmoid(pred)
        if self.training:
            label = torch.concat([input['src_obj_aff'], input['tgt_obj_aff']], dim=0)
            loss_bce = nn.BCELoss()(pred, label)
            loss_dict = {'bce': loss_bce}
            return pred, loss_dict
        else:
            return pred, obj_pcs_feats

    def _freeze_stages(self, exclude_key=None):
        """Freeze stages param and norm stats."""
        for n, m in self.named_parameters():
            if exclude_key:
                if isinstance(exclude_key, str):
                    if not exclude_key in n:
                        m.requires_grad = False
                elif isinstance(exclude_key, list):
                    count = 0
                    for i in range(len(exclude_key)):
                        i_layer = str(exclude_key[i])
                        if i_layer in n:
                            count += 1
                    if count == 0:
                        m.requires_grad = False
                    elif count > 0:
                        print('Finetune layer in backbone:', n)
                else:
                    assert AttributeError("Dont support the type of exclude_key!")
            else:
                m.requires_grad = False

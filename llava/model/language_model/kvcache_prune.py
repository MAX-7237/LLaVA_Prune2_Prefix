import torch
from transformers.cache_utils import Cache


def _prune_dynamic_cache_by_keep_seq_idx_inplace(cache: Cache, keep_seq_idx: torch.Tensor):
    """
    按给定的 keep_seq_idx 对 DynamicCache 里的所有层 K/V 做同步裁剪（原地替换）。

    参数:
        cache: HF DynamicCache / Cache
        keep_seq_idx: [S_new]，表示保留哪些旧序列位置

    支持常见 cache layout:
        - (B, H, S, D)  => seq dim = -2
        - (B, S, H, D)  => seq dim = -3
    """
    if cache is None:
        return

    if not (hasattr(cache, "key_cache") and hasattr(cache, "value_cache")):
        return

    key_cache = cache.key_cache
    value_cache = cache.value_cache

    keep_seq_idx = keep_seq_idx.to(torch.long)

    new_len = None

    for i in range(len(key_cache)):
        k = key_cache[i]
        v = value_cache[i]

        if k is None or v is None:
            continue

        # 判断 seq 维
        if k.dim() >= 4:
            if k.size(-2) >= keep_seq_idx.max().item() + 1:
                seq_dim_k = -2   # [B,H,S,D]
            elif k.size(-3) >= keep_seq_idx.max().item() + 1:
                seq_dim_k = -3   # [B,S,H,D]
            else:
                raise ValueError(f"Cannot infer seq dim for key cache at layer {i}, shape={tuple(k.shape)}")
        else:
            raise ValueError(f"Unexpected key cache dim at layer {i}, shape={tuple(k.shape)}")

        if v.dim() >= 4:
            if v.size(-2) >= keep_seq_idx.max().item() + 1:
                seq_dim_v = -2
            elif v.size(-3) >= keep_seq_idx.max().item() + 1:
                seq_dim_v = -3
            else:
                raise ValueError(f"Cannot infer seq dim for value cache at layer {i}, shape={tuple(v.shape)}")
        else:
            raise ValueError(f"Unexpected value cache dim at layer {i}, shape={tuple(v.shape)}")

        key_cache[i] = torch.index_select(k, dim=seq_dim_k, index=keep_seq_idx.to(k.device))
        value_cache[i] = torch.index_select(v, dim=seq_dim_v, index=keep_seq_idx.to(v.device))

        if new_len is None:
            new_len = key_cache[i].size(seq_dim_k)

    if new_len is not None:
        if hasattr(cache, "seen_tokens"):
            cache.seen_tokens = new_len
        if hasattr(cache, "_seen_tokens"):
            cache._seen_tokens = new_len
            
            
def build_keep_seq_idx_for_last_vis(
    total_seq_len: int,
    sys_prompt_len: int,
    image_token_len: int,
    min_image_token_len: int,
    device: torch.device,
):
    """
    构造整个序列的 keep_seq_idx：
    - prefix 全保留
    - visual 只保留最后 min_image_token_len 个
    - suffix 全保留
    """
    vis_start = sys_prompt_len
    vis_end = sys_prompt_len + image_token_len

    if min_image_token_len < 0 or min_image_token_len > image_token_len:
        raise ValueError(
            f"Invalid min_image_token_len={min_image_token_len}, image_token_len={image_token_len}"
        )

    prefix_idx = torch.arange(0, vis_start, device=device, dtype=torch.long)
    keep_vis_start = vis_end - min_image_token_len
    vis_idx = torch.arange(keep_vis_start, vis_end, device=device, dtype=torch.long)
    suffix_idx = torch.arange(vis_end, total_seq_len, device=device, dtype=torch.long)

    keep_seq_idx = torch.cat([prefix_idx, vis_idx, suffix_idx], dim=0)
    return keep_seq_idx
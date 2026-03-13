import torch
from typing import Optional

#注意，关于位置编码的处理，剪枝后选择重新排序

def prune_with_keep_vis_idx_4dmask(
    hidden_states: torch.Tensor,
    attention_mask_4d: Optional[torch.Tensor],
    attention_mask_2d: Optional[torch.Tensor],
    position_ids: Optional[torch.LongTensor],
    keep_vis_idx: torch.Tensor,
    sys_prompt_len: int,
    image_token_len: int,
):
    """
    hidden_states:      [B, L, D]
    attention_mask_4d:  [B, 1, L, L] 或 None
    attention_mask_2d:  [B, L] 或 None
    position_ids:       [1, L] 或 [B, L] 或 None
    keep_vis_idx:       [B, K]   相对视觉 token 下标
    """
    B, L, D = hidden_states.shape
    vis_start = sys_prompt_len
    vis_end = sys_prompt_len + image_token_len
    device = hidden_states.device

    new_hidden_states = []
    new_attention_mask_4d = [] if attention_mask_4d is not None else None
    new_attention_mask_2d = [] if attention_mask_2d is not None else None
    new_position_ids = [] if position_ids is not None else None
    keep_seq_indices_all = []

    for b in range(B):
        keep_vis_b = keep_vis_idx[b]  # [K]

        prefix_idx = torch.arange(0, vis_start, device=device, dtype=torch.long)
        vis_idx_abs = keep_vis_b + vis_start
        suffix_idx = torch.arange(vis_end, L, device=device, dtype=torch.long)

        keep_seq_idx = torch.cat([prefix_idx, vis_idx_abs, suffix_idx], dim=0)  # [L']
        keep_seq_indices_all.append(keep_seq_idx)

        # hidden_states: [1, L', D]
        new_h = hidden_states[b:b+1][:, keep_seq_idx, :]
        new_hidden_states.append(new_h)

        # 4D mask: [1, 1, L', L']
        if new_attention_mask_4d is not None:
            mask_b = attention_mask_4d[b:b+1]                  # [1,1,L,L]
            mask_b = mask_b[:, :, keep_seq_idx, :]             # 先裁 query 维
            mask_b = mask_b[:, :, :, keep_seq_idx]             # 再裁 key 维
            new_attention_mask_4d.append(mask_b)

        # 2D mask: [1, L']
        if new_attention_mask_2d is not None:
            mask2d_b = attention_mask_2d[b:b+1][:, keep_seq_idx]
            new_attention_mask_2d.append(mask2d_b)

        # position_ids: [1, L']
        # 这里的处理方式是，直接使用新的长度编号ids，而不是使用原来的位置编码
        if new_position_ids is not None:
            new_len = keep_seq_idx.numel()
            pos_b = torch.arange(new_len, device=device, dtype=torch.long).unsqueeze(0)
            new_position_ids.append(pos_b)

    hidden_states = torch.cat(new_hidden_states, dim=0)

    if new_attention_mask_4d is not None:
        attention_mask_4d = torch.cat(new_attention_mask_4d, dim=0)

    if new_attention_mask_2d is not None:
        attention_mask_2d = torch.cat(new_attention_mask_2d, dim=0)

    if new_position_ids is not None:
        position_ids = torch.cat(new_position_ids, dim=0)

    return hidden_states, attention_mask_4d, attention_mask_2d, position_ids, keep_seq_indices_all


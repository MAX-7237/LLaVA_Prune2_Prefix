import torch
import torch.nn.functional as F


def topk_attention_merge_window_tokens(
    hidden_states: torch.Tensor,
    attn_weights: torch.Tensor,
    sys_prompt_len: int,
    cur_image_token_len: int,
    window_start: int,
    prune_k: int,
    keep_top_m: int,
    lambda_percent: float = 0.5,
    density_dn: float | None = None,
    eps: float = 1e-8,
):
    if hidden_states.shape[0] != 1:
        raise NotImplementedError("Currently only supports batch_size=1.")

    device = hidden_states.device

    window_end = min(window_start + prune_k, cur_image_token_len)
    cand_rel_idx = torch.arange(window_start, window_end, device=device, dtype=torch.long)
    actual_k = int(cand_rel_idx.numel())
    if actual_k == 0:
        keep_vis_idx = torch.arange(0, cur_image_token_len, device=device, dtype=torch.long).unsqueeze(0)
        cand_scores = torch.empty((0,), device=device, dtype=attn_weights.dtype)
        anchor_rel_idx = torch.empty((0,), device=device, dtype=torch.long)
        return hidden_states, keep_vis_idx, anchor_rel_idx, cand_scores

    keep_top_m = int(min(keep_top_m, actual_k))
    cand_abs_idx = sys_prompt_len + cand_rel_idx

    # 1) importance = avg attn from suffix (non-pruned) -> window
    q_len=attn_weights.shape[-2]  # 当前序列总长度（prefill：sys+vision+text）
    # 使用Windows之后的token对其打分--suffix_q_abs_start = sys_prompt_len + window_end
    #使用text token对其打分：
    suffix_q_abs_start = sys_prompt_len + cur_image_token_len
    suffix_q_abs_end = q_len #改好了bug

    if suffix_q_abs_start < suffix_q_abs_end:
        suffix_attn = attn_weights[0, :, suffix_q_abs_start:suffix_q_abs_end, :]  # (H, Qs, K)
        cand_attn = suffix_attn[:, :, cand_abs_idx]  # (H, Qs, actual_k)
        cand_scores = cand_attn.mean(dim=(0, 1))  # (actual_k,)
    else:
        last_query_idx = attn_weights.shape[-2] - 1
        last_q_attn = attn_weights[0, :, last_query_idx, :]  # (H, K)
        cand_scores = last_q_attn[:, cand_abs_idx].mean(dim=0)  # (actual_k,)

    # 2) select important by lambda_percent
    lambda_percent = float(lambda_percent)
    lambda_percent = max(0.0, min(1.0, lambda_percent))
    num_imp = int(round(actual_k * lambda_percent))
    num_imp = max(1, min(actual_k, num_imp))

    _, imp_pos = torch.topk(cand_scores, k=num_imp, largest=True, sorted=False)
    imp_rel_idx = cand_rel_idx[imp_pos]
    imp_abs_idx = sys_prompt_len + imp_rel_idx

    # 3) choose centers among important tokens (DO IN FP32 to avoid fp16 overflow)
    x_imp = hidden_states[0, imp_abs_idx, :].to(torch.float32)  # fp32
    x_imp_n = F.normalize(x_imp, dim=-1)

    cos_ij = torch.matmul(x_imp_n, x_imp_n.transpose(0, 1))  # fp32
    d_ij = 1.0 - cos_ij  # fp32

    if density_dn is None:
        d_n = d_ij.mean().clamp_min(eps)
    else:
        d_n = torch.tensor(float(density_dn), device=device, dtype=torch.float32).clamp_min(eps)

    rho = torch.exp(-d_ij / d_n).sum(dim=1)  # fp32

    first_center_local = int(torch.argmax(rho).item())
    centers_local = [first_center_local]

    while len(centers_local) < keep_top_m and len(centers_local) < num_imp:
        centers_tensor = torch.tensor(centers_local, device=device, dtype=torch.long)

        d_to_centers = d_ij[:, centers_tensor]  # fp32
        mean_d = d_to_centers.mean(dim=1)       # fp32

        chosen_mask = torch.zeros(num_imp, device=device, dtype=torch.bool)
        chosen_mask[centers_tensor] = True

        # SAFE min value for dtype (fp32 here, but keep generic)
        neg_inf = torch.finfo(mean_d.dtype).min
        mean_d = mean_d.masked_fill(chosen_mask, neg_inf)

        next_center_local = int(torch.argmax(mean_d).item())
        centers_local.append(next_center_local)

    centers_local = torch.tensor(centers_local, device=device, dtype=torch.long)
    center_rel_idx = imp_rel_idx[centers_local]
    center_rel_idx, _ = torch.sort(center_rel_idx)
    center_abs_idx = sys_prompt_len + center_rel_idx
    num_centers = int(center_rel_idx.numel())

    if num_centers < keep_top_m:
        center_set = set(center_rel_idx.tolist())
        sorted_pos = torch.argsort(cand_scores, descending=True)
        extra = []
        for p in sorted_pos.tolist():
            r = int(cand_rel_idx[p].item())
            if r not in center_set:
                extra.append(r)
                center_set.add(r)
            if len(extra) + num_centers >= keep_top_m:
                break
        if len(extra) > 0:
            extra_rel = torch.tensor(extra, device=device, dtype=torch.long)
            center_rel_idx = torch.cat([center_rel_idx, extra_rel], dim=0)
            center_rel_idx, _ = torch.sort(center_rel_idx)
            center_abs_idx = sys_prompt_len + center_rel_idx

    # 4) merge all non-center window tokens to nearest center
    hidden_states = hidden_states.clone()

    is_center = torch.zeros(actual_k, device=device, dtype=torch.bool)
    valid = (center_rel_idx >= window_start) & (center_rel_idx < window_end)
    center_pos_in_cand = (center_rel_idx[valid] - window_start)
    if center_pos_in_cand.numel() > 0:
        is_center[center_pos_in_cand] = True

    merge_rel_idx = cand_rel_idx[~is_center]
    merge_abs_idx = sys_prompt_len + merge_rel_idx

    if merge_abs_idx.numel() > 0 and center_abs_idx.numel() > 0:
        x_center = hidden_states[0, center_abs_idx, :]
        x_merge = hidden_states[0, merge_abs_idx, :]

        x_center_n = F.normalize(x_center.to(torch.float32), dim=-1)
        x_merge_n = F.normalize(x_merge.to(torch.float32), dim=-1)

        sim = torch.matmul(x_merge_n, x_center_n.transpose(0, 1))  # fp32
        nearest = sim.argmax(dim=-1)  # (M,)

        merged_sum = torch.zeros_like(x_center)
        merged_cnt = torch.zeros((x_center.shape[0],), device=device, dtype=x_center.dtype)

        merged_sum.index_add_(0, nearest, x_merge)
        merged_cnt.index_add_(0, nearest, torch.ones_like(nearest, dtype=x_center.dtype))

        denom = (1.0 + merged_cnt).unsqueeze(-1)
        new_center = (x_center + merged_sum) / denom
        hidden_states[0, center_abs_idx, :] = new_center

    # 5) keep indices
    prefix_rel_idx = torch.arange(0, window_start, device=device, dtype=torch.long)
    suffix_rel_idx = torch.arange(window_end, cur_image_token_len, device=device, dtype=torch.long)
    keep_vis_idx = torch.cat([prefix_rel_idx, center_rel_idx, suffix_rel_idx], dim=0).unsqueeze(0)

    anchor_rel_idx = center_rel_idx
    return hidden_states, keep_vis_idx, anchor_rel_idx, cand_scores
"""Loss from MLR/libero/lifelong/runbook_core.py and similarity from algos/mlr.py.
Only replace file loading with the PiPER compact train features."""
import math,itertools
import torch
import torch.nn.functional as F

def ifa_loss(last_feat, features, task_ids, current_task, info, negatives, gamma):
    """Mean over current samples and selected task pairs, retaining source angles.

    Language is modality 0 at time 0. Negative references retain old task 0.pt.
    """
    if features.ndim == 5:
        if features.shape[1] != 1:
            raise ValueError('Expected singleton saved feature batch axis')
        features = features.squeeze(1)
    if features.ndim != 4 or features.shape[2] != 4:
        raise ValueError('Expected [B,T,M=4,E]')
    ids = torch.as_tensor(task_ids, device=last_feat.device)
    selected = ids == current_task
    zero = last_feat.sum() * 0.0
    if info is None or not selected.any():
        return zero
    tids = [int(t) for t in info['task_ids']]
    if current_task not in tids:
        return zero
    pos = tids.index(current_task)
    mask = torch.as_tensor(info['selected_pair_mask'])
    peers = [t for i, t in enumerate(tids) if t != current_task and bool(mask[pos, i])]
    if not peers:
        return zero
    def norm(x):
        return x / (x.norm(p=2, dim=-1, keepdim=True) + 1e-8)
    z = norm(last_feat[selected])
    positive = norm(features[selected, 0, 0, :].to(z).detach())
    theta_pos = torch.acos((z * positive).sum(-1).clamp(-1 + 1e-6, 1 - 1e-6))
    values = []
    for peer in peers:
        negative = norm(negatives[peer].to(z).detach())
        theta_neg = torch.acos((z * negative).sum(-1).clamp(-1 + 1e-6, 1 - 1e-6))
        cos_ab = torch.as_tensor(info['sim_language'][pos, tids.index(peer)],
                                device=z.device, dtype=z.dtype)
        phi = torch.acos(cos_ab.clamp(-1 + 1e-6, 1 - 1e-6))
        values.append(torch.relu(theta_pos - theta_neg + gamma * phi).mean())
    return torch.stack(values).mean()

def _pairwise_cosine_mean(feats_i, feats_j, eps=1e-8):
    """
    Strict pairwise cosine mean:

        Sim(T_i, T_j)
        = 1 / (Ni * Nj) * sum_i sum_j cos(h_i, h_j)

    Args:
        feats_i: [Ni, D]
        feats_j: [Nj, D]

    Return:
        scalar float
    """
    if feats_i is None or feats_j is None:
        return float("nan")

    if feats_i.numel() == 0 or feats_j.numel() == 0:
        return float("nan")

    feats_i = feats_i.float()
    feats_j = feats_j.float()

    if feats_i.dim() == 1:
        feats_i = feats_i.unsqueeze(0)

    if feats_j.dim() == 1:
        feats_j = feats_j.unsqueeze(0)

    feats_i = F.normalize(feats_i, dim=-1, eps=eps)
    feats_j = F.normalize(feats_j, dim=-1, eps=eps)

    # Exact algebraic identity; FP32 reduction order may differ slightly.
    return torch.dot(feats_i.mean(0), feats_j.mean(0)).item()



def similarity(all_features,current_task_id=3,top_ratio=.5):
    def _concat_task_features(items):
        return torch.cat(items,dim=0)
    task_ids = sorted(all_features.keys())
    num_tasks = len(task_ids)

    if current_task_id not in task_ids:
        raise RuntimeError(
            f"Current task {current_task_id} is missing from task_ids."
        )

    # ============================================================
    # 4. concatenate features per task
    # ============================================================
    task_features = {}

    for tid in task_ids:
        task_features[tid] = {
            "language": _concat_task_features(all_features[tid]["language"]),
            "agent": _concat_task_features(all_features[tid]["agent"]),
        }

    # ============================================================
    # 5. build pairwise similarity matrices
    # ============================================================
    sim_language = torch.zeros(num_tasks, num_tasks)
    sim_agent = torch.zeros(num_tasks, num_tasks)

    for i, ti in enumerate(task_ids):
        for j, tj in enumerate(task_ids):
            sim_language[i, j] = _pairwise_cosine_mean(
                task_features[ti]["language"],
                task_features[tj]["language"],
            )

            sim_agent[i, j] = _pairwise_cosine_mean(
                task_features[ti]["agent"],
                task_features[tj]["agent"],
            )

    # ============================================================
    # 6. construct all non-diagonal candidate pairs
    # ============================================================
    candidate_pairs = []
    lang_scores = []
    agent_scores = []

    for ti, tj in itertools.combinations(task_ids, 2):
        i = task_ids.index(ti)
        j = task_ids.index(tj)

        candidate_pairs.append((ti, tj))
        lang_scores.append(sim_language[i, j].item())
        agent_scores.append(sim_agent[i, j].item())

    # ============================================================
    # 7. select top ceil(50%) by language and agent-view
    # ============================================================
    selected_pairs = []
    selected_pair_mask = torch.zeros(num_tasks, num_tasks, dtype=torch.bool)

    lang_top_pairs = []
    agent_top_pairs = []

    if len(candidate_pairs) > 0:
        lang_scores_t = torch.tensor(lang_scores)
        agent_scores_t = torch.tensor(agent_scores)

        k = max(1, math.ceil(len(candidate_pairs) * top_ratio))

        lang_top_idx = torch.topk(
            lang_scores_t,
            k=k,
            largest=True,
        ).indices.tolist()

        agent_top_idx = torch.topk(
            agent_scores_t,
            k=k,
            largest=True,
        ).indices.tolist()

        lang_top_pairs = [
            (candidate_pairs[idx], lang_scores[idx])
            for idx in lang_top_idx
        ]

        agent_top_pairs = [
            (candidate_pairs[idx], agent_scores[idx])
            for idx in agent_top_idx
        ]

        selected_indices = sorted(
            list(set(lang_top_idx).intersection(set(agent_top_idx)))
        )

        # 只保留包含当前任务的 pair
        for idx in selected_indices:
            ti, tj = candidate_pairs[idx]

            if current_task_id not in (ti, tj):
                continue

            selected_pairs.append((ti, tj))

            i = task_ids.index(ti)
            j = task_ids.index(tj)

            selected_pair_mask[i, j] = True
            selected_pair_mask[j, i] = True

    ifa_info = {
        "task_ids": task_ids,
        "sim_language": sim_language,
        "sim_agent": sim_agent,
        "selected_pair_mask": selected_pair_mask,
        "selected_pairs": selected_pairs,

        # debug info
        "candidate_pairs": candidate_pairs,
        "lang_top_pairs": lang_top_pairs,
        "agent_top_pairs": agent_top_pairs,
    }

    return ifa_info

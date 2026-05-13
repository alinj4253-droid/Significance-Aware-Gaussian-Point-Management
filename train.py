import os
import sys
import time
import json
import uuid
import math
import torch
from random import randint
from tqdm import tqdm
from argparse import ArgumentParser, Namespace
from utils.loss_utils import l1_loss, ssim
from utils.image_utils import psnr
from utils.general_utils import safe_state, inverse_sigmoid
from gaussian_renderer import render, network_gui
from scene import Scene, GaussianModel
from arguments import ModelParams, PipelineParams, OptimizationParams, GroupingParams
from lpm.lpm import LPM

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

def append_jsonl(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")

def save_json(path, record):
    with open(path, "w") as f:
        json.dump(record, f, indent=2)

def clamp_ratio(x):
    return max(0.0, min(1.0, float(x)))

def sync_tensor_length(tensor, new_len, device, dtype):
    if tensor is None:
        return torch.zeros((new_len,), device=device, dtype=dtype)
    cur_len = tensor.shape[0]
    if cur_len == new_len:
        return tensor
    if cur_len > new_len:
        return tensor[:new_len]
    pad = torch.zeros((new_len - cur_len,), device=device, dtype=dtype)
    return torch.cat((tensor, pad), dim=0)

def topk_mask(values, ratio):
    ratio = clamp_ratio(ratio)
    n = values.shape[0]
    mask = torch.zeros((n,), dtype=torch.bool, device=values.device)
    if n == 0 or ratio <= 0.0:
        return mask
    k = max(1, int(math.ceil(n * ratio)))
    k = min(k, n)
    inds = torch.topk(values, k).indices
    mask[inds] = True
    return mask

def bottomk_mask(values, candidate_mask, ratio):
    ratio = clamp_ratio(ratio)
    mask = torch.zeros(candidate_mask.shape, dtype=torch.bool, device=candidate_mask.device)
    candidate_idx = torch.where(candidate_mask)[0]
    n = candidate_idx.numel()
    if n == 0 or ratio <= 0.0:
        return mask
    k = max(1, int(math.ceil(n * ratio)))
    k = min(k, n)
    candidate_vals = values[candidate_idx]
    sel_local = torch.topk(candidate_vals, k, largest=False).indices
    sel_idx = candidate_idx[sel_local]
    mask[sel_idx] = True
    return mask

def select_topk_mask(values, candidate_mask, k, largest=True):
    mask = torch.zeros(candidate_mask.shape, dtype=torch.bool, device=candidate_mask.device)
    if k <= 0:
        return mask
    candidate_idx = torch.where(candidate_mask)[0]
    n = candidate_idx.numel()
    if n == 0:
        return mask
    k = min(int(k), n)
    sel_local = torch.topk(values[candidate_idx], k, largest=largest).indices
    sel_idx = candidate_idx[sel_local]
    mask[sel_idx] = True
    return mask

def masked_minmax_norm(values, mask):
    out = torch.zeros_like(values)
    idx = torch.where(mask)[0]
    if idx.numel() == 0:
        return out
    v = values[idx]
    vmin = v.min()
    vmax = v.max()
    if torch.abs(vmax - vmin) < 1e-8:
        out[idx] = 0.5
    else:
        out[idx] = (v - vmin) / (vmax - vmin)
    return out

def build_grad_scores(gaussians):
    n = gaussians.get_xyz.shape[0]
    device = gaussians.get_xyz.device
    grad_scores = torch.zeros((n,), device=device)
    if gaussians.xyz_gradient_accum.shape[0] == n and gaussians.denom.shape[0] == n:
        grad_scores = (gaussians.xyz_gradient_accum / torch.clamp(gaussians.denom, min=1.0)).squeeze(-1)
        grad_scores[torch.isnan(grad_scores)] = 0.0
    return grad_scores

def build_protect_mask(gaussians, iteration, protect_until, opacity_ratio, grad_ratio):
    n = gaussians.get_xyz.shape[0]
    device = gaussians.get_xyz.device
    protect_until = sync_tensor_length(protect_until, n, device, torch.long)
    protect_mask = torch.zeros((n,), dtype=torch.bool, device=device)
    if n == 0:
        opacity_scores = torch.zeros((0,), device=device)
        grad_scores = torch.zeros((0,), device=device)
        return protect_mask, protect_until, opacity_scores, grad_scores
    protect_mask |= protect_until >= int(iteration)
    opacity_scores = gaussians.get_opacity.detach().squeeze(-1)
    grad_scores = build_grad_scores(gaussians)
    if clamp_ratio(opacity_ratio) > 0.0:
        protect_mask |= topk_mask(opacity_scores, opacity_ratio)
    if clamp_ratio(grad_ratio) > 0.0:
        protect_mask |= topk_mask(grad_scores, grad_ratio)
    return protect_mask, protect_until, opacity_scores, grad_scores

def get_under_training_mask(gaussians, under_training_ratio, grouping_method="Random", candidate_mask=None):
    num_gaussian = gaussians._xyz.shape[0]
    full_mask = torch.zeros((num_gaussian,), dtype=torch.bool, device="cuda")
    if num_gaussian == 0:
        return full_mask
    if candidate_mask is None:
        candidate_mask = torch.ones((num_gaussian,), dtype=torch.bool, device="cuda")
    candidate_idx = torch.where(candidate_mask)[0]
    num_candidate = candidate_idx.numel()
    if num_candidate == 0:
        return full_mask
    under_training_ratio = clamp_ratio(under_training_ratio)
    if under_training_ratio >= 0.999:
        full_mask[candidate_idx] = True
        return full_mask
    sample_num = max(1, int(num_candidate * under_training_ratio))
    sample_num = min(sample_num, num_candidate)
    if grouping_method == "Random":
        sel_local = torch.randperm(num_candidate, device="cuda")[:sample_num]
        sel_idx = candidate_idx[sel_local]
    elif grouping_method == "Volume-weighted":
        theta_all = torch.prod(gaussians.get_scaling, dim=-1).squeeze(-1)[candidate_idx]
        prob_ut = theta_all / torch.clamp(torch.sum(theta_all), min=1e-12)
        sel_local = torch.multinomial(prob_ut, sample_num, replacement=False)
        sel_idx = candidate_idx[sel_local]
    elif grouping_method == "Opacity-weighted":
        theta_all = gaussians.get_opacity.squeeze(-1)[candidate_idx]
        prob_ut = theta_all / torch.clamp(torch.sum(theta_all), min=1e-12)
        sel_local = torch.multinomial(prob_ut, sample_num, replacement=False)
        sel_idx = candidate_idx[sel_local]
    elif grouping_method == "Opacity-Volume-weighted":
        theta_all = gaussians.get_opacity.squeeze(-1)[candidate_idx]
        theta_all = theta_all * torch.prod(gaussians.get_scaling, dim=-1).squeeze(-1)[candidate_idx]
        prob_ut = theta_all / torch.clamp(torch.sum(theta_all), min=1e-12)
        sel_local = torch.multinomial(prob_ut, sample_num, replacement=False)
        sel_idx = candidate_idx[sel_local]
    else:
        raise NotImplementedError
    full_mask[sel_idx] = True
    return full_mask

def get_grouping_plan(iteration, opt, group_training, intervention_active):
    recovery_from_iter = int(getattr(group_training, "recovery_from_iter", 0))
    if recovery_from_iter > 0 and iteration >= recovery_from_iter:
        if intervention_active:
            return "clear", 1.0
        return "none", 1.0
    if not getattr(group_training, "Grouping", False):
        return "none", 1.0
    protected_until = max(opt.densify_until_iter, opt.reset_until_iter)
    effective_from_iter = max(group_training.grouping_from_iter, protected_until + 1)
    effective_late_from_iter = max(group_training.grouping_late_from_iter, effective_from_iter)
    if iteration <= group_training.grouping_warmup_iter:
        return "none", 1.0
    if iteration < effective_from_iter:
        return "none", 1.0
    if iteration > group_training.grouping_until_iter:
        if intervention_active:
            return "clear", 1.0
        return "none", 1.0
    if iteration >= effective_late_from_iter:
        current_interval = group_training.grouping_interval_late
        current_utr = group_training.UTR_late
    else:
        current_interval = group_training.grouping_interval_main
        current_utr = group_training.UTR_main
    if current_interval > 0 and iteration % current_interval == 0:
        return "group", current_utr
    if intervention_active:
        return "regularize_apply", current_utr
    return "none", current_utr

def apply_opacity_noise(gaussians, intervention_mask, group_training):
    if intervention_mask is None:
        return None, 0
    target_idx = torch.where(intervention_mask)[0]
    if target_idx.numel() == 0:
        return None, 0
    with torch.no_grad():
        saved_logits = gaussians._opacity.data[target_idx].clone()
        base_opacity = gaussians.get_opacity.detach()[target_idx]
        noise = 1.0 + torch.randn_like(base_opacity) * float(group_training.opacity_noise_std)
        noise = torch.clamp(noise, min=float(group_training.opacity_noise_min_factor), max=float(group_training.opacity_noise_max_factor))
        noisy_opacity = torch.clamp(base_opacity * noise, min=1e-4, max=1.0 - 1e-4)
        gaussians._opacity.data[target_idx] = inverse_sigmoid(noisy_opacity)
    return ("opacity_noise", target_idx, saved_logits), int(target_idx.numel())

def apply_dropout(gaussians, intervention_mask, group_training):
    if intervention_mask is None:
        return None, 0
    target_idx = torch.where(intervention_mask)[0]
    if target_idx.numel() == 0:
        return None, 0
    with torch.no_grad():
        keep = torch.rand((target_idx.numel(),), device=target_idx.device) >= float(group_training.dropout_rate)
        drop_idx = target_idx[~keep]
        if drop_idx.numel() == 0:
            return None, 0
        saved_logits = gaussians._opacity.data[drop_idx].clone()
        drop_opacity = torch.full_like(gaussians._opacity.data[drop_idx], float(group_training.dropout_opacity))
        drop_opacity = torch.clamp(drop_opacity, min=1e-4, max=1.0 - 1e-4)
        gaussians._opacity.data[drop_idx] = inverse_sigmoid(drop_opacity)
    return ("dropout", drop_idx, saved_logits), int(drop_idx.numel())

def apply_regularization(gaussians, intervention_mask, group_training):
    mode = str(group_training.regularization_mode)
    if mode == "opacity_noise":
        return apply_opacity_noise(gaussians, intervention_mask, group_training)
    if mode == "dropout":
        return apply_dropout(gaussians, intervention_mask, group_training)
    return None, 0

def restore_regularization_state(gaussians, reg_state):
    if reg_state is None:
        return
    _, target_idx, saved_logits = reg_state
    with torch.no_grad():
        gaussians._opacity.data[target_idx] = saved_logits

def build_significance_candidate_mask(gaussians, protect_mask, grad_scores, group_training):
    vis_scores = gaussians.vis_ema.detach()
    opacity_scores = gaussians.get_opacity.detach().squeeze(-1)

    candidate_mask = ~protect_mask
    if not bool(torch.any(candidate_mask).item()):
        return candidate_mask

    low_grad_mask = bottomk_mask(grad_scores, candidate_mask, group_training.significance_low_grad_ratio)
    low_vis_mask = vis_scores < float(group_training.significance_candidate_vis_max)
    low_opacity_mask = opacity_scores < float(group_training.significance_candidate_opacity_max)
    low_alpha_mask = gaussians.alpha_ema.detach() < float(group_training.significance_candidate_alpha_max)

    return candidate_mask & (low_vis_mask | low_opacity_mask | low_alpha_mask | low_grad_mask)

def build_significance_scores(gaussians, candidate_mask, grad_scores, group_training):
    n = gaussians.get_xyz.shape[0]
    device = gaussians.get_xyz.device
    prune_score = torch.zeros((n,), device=device)
    if n == 0 or not bool(torch.any(candidate_mask).item()):
        return prune_score

    vis_scores = gaussians.vis_ema.detach()
    alpha_scores = gaussians.alpha_ema.detach()
    near_scores = gaussians.near_ema.detach()

    vis_norm = masked_minmax_norm(vis_scores, candidate_mask)
    alpha_norm = masked_minmax_norm(alpha_scores, candidate_mask)
    grad_norm = masked_minmax_norm(grad_scores, candidate_mask)
    near_norm = masked_minmax_norm(near_scores, candidate_mask)

    prune_score = (
        float(group_training.significance_weight_visibility) * (1.0 - vis_norm) +
        float(group_training.significance_weight_alpha) * (1.0 - alpha_norm) +
        float(group_training.significance_weight_gradient) * (1.0 - grad_norm) +
        float(group_training.significance_weight_near) * (1.0 - near_norm)
    )
    return prune_score

def build_significance_prune_mask(gaussians, protect_mask, grad_scores, group_training):
    n = gaussians.get_xyz.shape[0]
    device = gaussians.get_xyz.device
    prune_mask = torch.zeros((n,), dtype=torch.bool, device=device)
    if n == 0:
        return prune_mask

    candidate_mask = build_significance_candidate_mask(gaussians, protect_mask, grad_scores, group_training)
    if not bool(torch.any(candidate_mask).item()):
        return prune_mask

    prune_score = build_significance_scores(gaussians, candidate_mask, grad_scores, group_training)

    candidate_idx = torch.where(candidate_mask)[0]
    if candidate_idx.numel() == 0:
        return prune_mask

    max_ratio = clamp_ratio(group_training.significance_max_prune_per_iter)
    max_prune = max(1, int(math.ceil(n * max_ratio)))
    max_prune = min(max_prune, candidate_idx.numel())

    sel_local = torch.topk(prune_score[candidate_idx], max_prune, largest=True).indices
    sel_idx = candidate_idx[sel_local]
    prune_mask[sel_idx] = True
    return prune_mask

def apply_target_point_pruning(gaussians, iteration, group_training, protect_until):
    target_points = int(getattr(group_training, "target_points", 0))
    if target_points <= 0:
        return 0, 0, protect_until
    target_min_points = int(getattr(group_training, "target_min_points", 0))
    effective_target = max(target_points, target_min_points)
    from_iter = int(getattr(group_training, "target_points_from_iter", 0))
    until_iter = int(getattr(group_training, "target_points_until_iter", 0))
    interval = max(1, int(getattr(group_training, "target_points_interval", 100)))
    if iteration < from_iter:
        return 0, 0, protect_until
    if until_iter > 0 and iteration > until_iter:
        return 0, 0, protect_until
    if iteration % interval != 0:
        return 0, 0, protect_until

    n = gaussians.get_xyz.shape[0]
    if n <= effective_target:
        return 0, 0, protect_until

    protect_mask, protect_until, _, grad_scores = build_protect_mask(
        gaussians,
        iteration,
        protect_until,
        group_training.significance_protect_opacity_ratio,
        group_training.significance_protect_grad_ratio
    )
    protect_count = int(protect_mask.sum().item())
    candidate_mask = ~protect_mask
    if not bool(torch.any(candidate_mask).item()):
        return 0, protect_count, protect_until

    excess = n - effective_target
    max_ratio = clamp_ratio(getattr(group_training, "target_points_max_prune_per_iter", 0.0))
    if max_ratio > 0.0:
        max_prune = max(1, int(math.ceil(n * max_ratio)))
        prune_quota = min(excess, max_prune)
    else:
        prune_quota = excess
    prune_quota = min(prune_quota, int(candidate_mask.sum().item()))
    if prune_quota <= 0:
        return 0, protect_count, protect_until

    strict_mask = build_significance_candidate_mask(gaussians, protect_mask, grad_scores, group_training)
    scored_mask = strict_mask if int(strict_mask.sum().item()) >= prune_quota else candidate_mask
    prune_score = build_significance_scores(gaussians, scored_mask, grad_scores, group_training)
    prune_mask = select_topk_mask(prune_score, scored_mask, prune_quota, largest=True)
    prune_count = int(prune_mask.sum().item())
    if prune_count > 0:
        gaussians.prune_points(prune_mask)
        protect_until = sync_tensor_length(protect_until, gaussians.get_xyz.shape[0], gaussians.get_xyz.device, torch.long)
    return prune_count, protect_count, protect_until

def apply_significance_pruning(gaussians, iteration, group_training, protect_until):
    min_points = int(getattr(group_training, "significance_min_points", 0))
    current_points = int(gaussians.get_xyz.shape[0])
    if min_points > 0 and current_points <= min_points:
        protect_until = sync_tensor_length(protect_until, gaussians.get_xyz.shape[0], gaussians.get_xyz.device, torch.long)
        return 0, 0, protect_until

    protect_mask, protect_until, _, grad_scores = build_protect_mask(
        gaussians,
        iteration,
        protect_until,
        group_training.significance_protect_opacity_ratio,
        group_training.significance_protect_grad_ratio
    )
    prune_mask = build_significance_prune_mask(gaussians, protect_mask, grad_scores, group_training)
    prune_count = int(prune_mask.sum().item())
    protect_count = int(protect_mask.sum().item())
    if prune_count > 0:
        gaussians.prune_points(prune_mask)
        protect_until = sync_tensor_length(protect_until, gaussians.get_xyz.shape[0], gaussians.get_xyz.device, torch.long)
    return prune_count, protect_count, protect_until

def prepare_output_and_logger(args):
    if not args.model_path:
        unique_str = os.getenv("OAR_JOB_ID") if os.getenv("OAR_JOB_ID") else str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss_func, elapsed, testing_iterations, scene, renderFunc, renderArgs, metrics_log_path):
    if tb_writer:
        tb_writer.add_scalar("train_loss_patches/l1_loss", Ll1.item(), iteration)
        tb_writer.add_scalar("train_loss_patches/total_loss", loss.item(), iteration)
        tb_writer.add_scalar("iter_time", elapsed, iteration)

    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = (
            {"name": "test", "cameras": scene.getTestCameras()},
            {"name": "train", "cameras": [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]},
        )

        for config in validation_configs:
            if config["cameras"] and len(config["cameras"]) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config["cameras"]):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and idx < 5:
                        tb_writer.add_images(config["name"] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config["name"] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss_func(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config["cameras"])
                l1_test /= len(config["cameras"])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config["name"], l1_test, psnr_test))
                append_jsonl(metrics_log_path, {
                    "type": "eval",
                    "iteration": iteration,
                    "split": config["name"],
                    "l1": float(l1_test),
                    "psnr": float(psnr_test),
                    "total_points": int(scene.gaussians.get_xyz.shape[0])
                })
                if tb_writer:
                    tb_writer.add_scalar(config["name"] + "/loss_viewpoint - l1_loss", l1_test, iteration)
                    tb_writer.add_scalar(config["name"] + "/loss_viewpoint - psnr", psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar("total_points", scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

def training(dataset, opt, pipe, group_training, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        model_params, first_iter = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1

    lpm = LPM(scene, gaussians, angle=opt.angle)

    train_log_path = os.path.join(scene.model_path, "train_log.jsonl")
    metrics_log_path = os.path.join(scene.model_path, "metrics_log.jsonl")
    summary_path = os.path.join(scene.model_path, "training_summary.json")
    open(train_log_path, "a").close()
    open(metrics_log_path, "a").close()
    wall_clock_start = time.time()

    protect_until = torch.zeros((gaussians.get_xyz.shape[0],), dtype=torch.long, device="cuda")
    current_intervention_mask = None
    current_protect_mask = None

    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn is None:
            network_gui.try_connect()
        while network_gui.conn is not None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam is not None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception:
                network_gui.conn = None

        iter_start.record()
        gaussians.update_learning_rate(iteration)

        protect_until = sync_tensor_length(protect_until, gaussians.get_xyz.shape[0], gaussians.get_xyz.device, torch.long)

        significance_pruned_count = 0
        significance_protect_count = 0
        target_pruned_count = 0
        target_protect_count = 0
        if bool(group_training.significance_pruning):
            if iteration >= int(group_training.significance_from_iter) and iteration <= min(int(group_training.significance_until_iter), int(opt.densify_until_iter)):
                if iteration % int(group_training.significance_interval) == 0:
                    significance_pruned_count, significance_protect_count, protect_until = apply_significance_pruning(gaussians, iteration, group_training, protect_until)
                    if significance_pruned_count > 0:
                        current_intervention_mask = None
                        current_protect_mask = None
        target_pruned_count, target_protect_count, protect_until = apply_target_point_pruning(gaussians, iteration, group_training, protect_until)
        if target_pruned_count > 0:
            current_intervention_mask = None
            current_protect_mask = None

        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        current_view_index, sampled_index = lpm.find_neighbor_cam(viewpoint_cam)

        if (iteration - 1) == debug_from:
            pipe.debug = True

        intervention_active = current_intervention_mask is not None and current_intervention_mask.numel() == gaussians.get_xyz.shape[0] and bool(torch.any(current_intervention_mask).item())
        action, current_utr = get_grouping_plan(iteration, opt, group_training, intervention_active)

        if action == "clear":
            current_intervention_mask = None
            current_protect_mask = None
        elif action == "group":
            protect_mask, protect_until, _, _ = build_protect_mask(
                gaussians,
                iteration,
                protect_until,
                group_training.protect_opacity_ratio,
                group_training.protect_grad_ratio
            )
            candidate_mask = ~protect_mask
            if iteration >= max(group_training.grouping_late_from_iter, max(opt.densify_until_iter, opt.reset_until_iter) + 1):
                utr_to_use = group_training.UTR_late
            else:
                utr_to_use = group_training.UTR_main
            under_training_mask = get_under_training_mask(gaussians, utr_to_use, group_training.grouping_method, candidate_mask)
            current_intervention_mask = candidate_mask & (~under_training_mask)
            current_protect_mask = protect_mask
        elif action == "regularize_apply":
            if current_intervention_mask is not None:
                current_intervention_mask = sync_tensor_length(current_intervention_mask, gaussians.get_xyz.shape[0], gaussians.get_xyz.device, torch.bool)
            if current_protect_mask is not None:
                current_protect_mask = sync_tensor_length(current_protect_mask, gaussians.get_xyz.shape[0], gaussians.get_xyz.device, torch.bool)

        reg_state = None
        regularized_count = 0
        if action in ["group", "regularize_apply"] and current_intervention_mask is not None:
            reg_state, regularized_count = apply_regularization(gaussians, current_intervention_mask, group_training)

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg)
        image = render_pkg["render"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]

        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        loss.backward()

        restore_regularization_state(gaussians, reg_state)

        with torch.no_grad():
            gaussians.update_importance_ema(visibility_filter, radii, viewpoint_cam.camera_center, float(group_training.significance_ema_decay))

        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            densify_added_count = 0
            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{ema_loss_for_log:.7f}",
                    "Pts": int(gaussians.get_xyz.shape[0]),
                    "UTR": round(float(current_utr), 3),
                    "GT": action
                })
                progress_bar.update(10)

            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    local_only = int(getattr(group_training, "local_densify_from_iter", 0)) > 0 and iteration >= int(group_training.local_densify_from_iter)
                    densify_added_count = lpm.points_addition(
                        opt.densify_grad_threshold,
                        size_threshold,
                        viewpoint_cam,
                        current_view_index,
                        sampled_index,
                        image,
                        gt_image,
                        local_only=local_only,
                        max_new_points=int(getattr(group_training, "max_new_points_per_densify", 0)),
                        grad_ratio=float(getattr(group_training, "local_densify_grad_ratio", 0.5)),
                        max_points=int(getattr(group_training, "max_points", 0)),
                    )
                    new_n = gaussians.get_xyz.shape[0]
                    protect_until = sync_tensor_length(protect_until, new_n, gaussians.get_xyz.device, torch.long)
                    if densify_added_count > 0:
                        protect_window = max(int(group_training.protect_new_points_iters), int(group_training.significance_protect_new_points_iters))
                        tail_count = min(int(densify_added_count), int(new_n))
                        protect_until[new_n - tail_count:new_n] = int(iteration + protect_window)

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            if iteration > opt.reset_from_iter and iteration % opt.reset_interval == 0 and iteration < opt.reset_until_iter:
                lpm.points_calibration(opt.densify_grad_threshold, viewpoint_cam, current_view_index, sampled_index, image, gt_image)

            append_jsonl(train_log_path, {
                "iteration": iteration,
                "loss": float(loss.item()),
                "l1": float(Ll1.item()),
                "ema_loss": float(ema_loss_for_log),
                "iter_time_ms": float(iter_start.elapsed_time(iter_end)),
                "total_points_active": int(gaussians.get_xyz.shape[0]),
                "group_action": action,
                "utr": float(current_utr),
                "regularized_count": int(regularized_count),
                "protect_count": int(current_protect_mask.sum().item()) if current_protect_mask is not None else 0,
                "intervention_count": int(current_intervention_mask.sum().item()) if current_intervention_mask is not None else 0,
                "significance_pruned_count": int(significance_pruned_count),
                "significance_protect_count": int(significance_protect_count),
                "target_pruned_count": int(target_pruned_count),
                "target_protect_count": int(target_protect_count),
                "densify_added_count": int(densify_added_count)
            })

            training_report(
                tb_writer,
                iteration,
                Ll1,
                loss,
                l1_loss,
                iter_start.elapsed_time(iter_end),
                testing_iterations,
                scene,
                render,
                (pipe, background),
                metrics_log_path
            )

            if iteration in saving_iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

            if iteration == opt.iterations:
                progress_bar.close()

    total_wall_time_sec = time.time() - wall_clock_start
    save_json(summary_path, {
        "model_path": scene.model_path,
        "source_path": dataset.source_path,
        "iterations": int(opt.iterations),
        "final_points": int(gaussians.get_xyz.shape[0]),
        "total_wall_time_sec": float(total_wall_time_sec),
        "total_wall_time_min": float(total_wall_time_sec / 60.0),
        "grouping_enabled": bool(group_training.Grouping),
        "grouping_method": str(group_training.grouping_method),
        "UTR_main": float(group_training.UTR_main),
        "UTR_late": float(group_training.UTR_late),
        "grouping_from_iter": int(group_training.grouping_from_iter),
        "grouping_late_from_iter": int(group_training.grouping_late_from_iter),
        "grouping_until_iter": int(group_training.grouping_until_iter),
        "grouping_interval_main": int(group_training.grouping_interval_main),
        "grouping_interval_late": int(group_training.grouping_interval_late),
        "regularization_mode": str(group_training.regularization_mode),
        "protect_new_points_iters": int(group_training.protect_new_points_iters),
        "protect_opacity_ratio": float(group_training.protect_opacity_ratio),
        "protect_grad_ratio": float(group_training.protect_grad_ratio),
        "opacity_noise_std": float(group_training.opacity_noise_std),
        "opacity_noise_min_factor": float(group_training.opacity_noise_min_factor),
        "opacity_noise_max_factor": float(group_training.opacity_noise_max_factor),
        "dropout_rate": float(group_training.dropout_rate),
        "dropout_opacity": float(group_training.dropout_opacity),
        "significance_pruning": bool(group_training.significance_pruning),
        "significance_from_iter": int(group_training.significance_from_iter),
        "significance_until_iter": int(group_training.significance_until_iter),
        "significance_interval": int(group_training.significance_interval),
        "significance_ema_decay": float(group_training.significance_ema_decay),
        "significance_protect_new_points_iters": int(group_training.significance_protect_new_points_iters),
        "significance_protect_opacity_ratio": float(group_training.significance_protect_opacity_ratio),
        "significance_protect_grad_ratio": float(group_training.significance_protect_grad_ratio),
        "significance_candidate_vis_max": float(group_training.significance_candidate_vis_max),
        "significance_candidate_opacity_max": float(group_training.significance_candidate_opacity_max),
        "significance_candidate_alpha_max": float(group_training.significance_candidate_alpha_max),
        "significance_low_grad_ratio": float(group_training.significance_low_grad_ratio),
        "significance_max_prune_per_iter": float(group_training.significance_max_prune_per_iter),
        "significance_weight_visibility": float(group_training.significance_weight_visibility),
        "significance_weight_alpha": float(group_training.significance_weight_alpha),
        "significance_weight_gradient": float(group_training.significance_weight_gradient),
        "significance_weight_near": float(group_training.significance_weight_near),
        "significance_min_points": int(getattr(group_training, "significance_min_points", 0)),
        "local_densify_from_iter": int(getattr(group_training, "local_densify_from_iter", 0)),
        "max_new_points_per_densify": int(getattr(group_training, "max_new_points_per_densify", 0)),
        "local_densify_grad_ratio": float(getattr(group_training, "local_densify_grad_ratio", 0.5)),
        "max_points": int(getattr(group_training, "max_points", 0)),
        "target_points": int(getattr(group_training, "target_points", 0)),
        "target_min_points": int(getattr(group_training, "target_min_points", 0)),
        "target_points_from_iter": int(getattr(group_training, "target_points_from_iter", 0)),
        "target_points_until_iter": int(getattr(group_training, "target_points_until_iter", 0)),
        "target_points_interval": int(getattr(group_training, "target_points_interval", 100)),
        "target_points_max_prune_per_iter": float(getattr(group_training, "target_points_max_prune_per_iter", 0.03)),
        "recovery_from_iter": int(getattr(group_training, "recovery_from_iter", 0))
    })

if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    gp = GroupingParams(parser)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    safe_state(args.quiet)
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        gp.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from
    )

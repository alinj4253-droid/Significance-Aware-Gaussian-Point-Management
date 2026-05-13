import random
import torch
import torchvision
import cv2
import numpy as np 
from random import randint
from torch import nn
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation

from LightGlue.lightglue import LightGlue, SuperPoint,DISK, SIFT

from lpm.zones_projection import get_points_in_cones, zones3d_projection
from lpm.utils import get_errormap, set_rays, get_paired_views
from lpm.region_matching import get_paired_regions

class LPM:
    def __init__(self, scene, gaussian_model, extractor="SuperPoint", matcher="LightGlue", angle=45):        
        self.extractor = self.initialize_extractor(extractor)
        self.matcher = self.initialize_matcher(matcher)
        self.scene = scene
        self.cams = scene.getTrainCameras()
        self.cv2_macher = False
        self.gaussians = gaussian_model
        self.angle = angle
        self.extent = self.scene.cameras_extent
        self.set_up()

    def initialize_extractor(self, extractor):
        """Initialize the feature extractor based on the given type."""
        extractors = {
            "SuperPoint": SuperPoint(max_num_keypoints=None),
            "DISK": DISK(max_num_keypoints=None),
            "SIFT": SIFT(max_num_keypoints=None) 
        }
        if extractor not in extractors:
            raise ValueError("Could not recognize extractor type!")
        return extractors[extractor].cuda()
    
    def initialize_matcher(self, matcher):
        """Initialize the matcher based on the given type."""
        matchers = {
            "LightGlue": LightGlue(features='superpoint', depth_confidence=0.9, width_confidence=0.95).cuda()
        }
        if matcher not in matchers:
            raise ValueError("Could not recognize matcher type!")
        return matchers[matcher]
    
    def set_up(self):
        """Setup the initial configurations for LPM operations."""
        set_rays(self.scene)
        self.paired_views = get_paired_views(self.scene, self.extractor, self.matcher, self.angle, self.cv2_macher)
        del self.extractor
        del self.matcher
        torch.cuda.empty_cache()
        
        
    def find_neighbor_cam(self, viewpoint_cam):
        # Find the index of the provided camera in the list of cameras
        camera_index = self.cams.index(viewpoint_cam)
        
        # Ensure there are paired views available for the indexed camera
        if len(self.paired_views[camera_index]) > 0:
            # Randomly select an index from the list of paired views for the camera
            random_index = randint(0, len(self.paired_views[camera_index]) - 1)
        else:
            # Handle the case where there are no paired views
            random_index = -1  

        return camera_index, random_index
    
    def _allocate_point_budget(self, clone_mask, clone_scores, split_mask, split_scores, max_new_points):
        if max_new_points is None or int(max_new_points) <= 0:
            return clone_mask, split_mask
        clone_idx = torch.where(clone_mask)[0]
        split_idx = torch.where(split_mask)[0]
        total_candidate = clone_idx.numel() + split_idx.numel()
        budget = min(int(max_new_points), total_candidate)
        if budget <= 0 or total_candidate <= budget:
            return clone_mask, split_mask

        combined_idx = torch.cat((clone_idx, split_idx), dim=0)
        combined_scores = torch.cat((clone_scores[clone_idx], split_scores[split_idx]), dim=0)
        combined_is_split = torch.cat(
            (
                torch.zeros((clone_idx.numel(),), dtype=torch.bool, device=clone_mask.device),
                torch.ones((split_idx.numel(),), dtype=torch.bool, device=clone_mask.device),
            ),
            dim=0,
        )
        top_local = torch.topk(combined_scores, budget, largest=True).indices
        keep_idx = combined_idx[top_local]
        keep_is_split = combined_is_split[top_local]

        clone_keep = torch.zeros_like(clone_mask)
        split_keep = torch.zeros_like(split_mask)
        clone_keep[keep_idx[~keep_is_split]] = True
        split_keep[keep_idx[keep_is_split]] = True
        return clone_keep, split_keep

    def _build_clone_candidate_mask(self, grads, grad_threshold, scene_extent, zones3d, grad_ratio=0.5, local_only=False):
        grad_scores = torch.norm(grads, dim=-1)
        scaling_mask = torch.max(self.gaussians.get_scaling, dim=1).values <= self.gaussians.percent_dense * scene_extent
        global_mask = torch.logical_and(grad_scores >= grad_threshold, scaling_mask)
        local_zone_mask = self.get_localized_points_mask(zones3d)
        local_mask = torch.logical_and(local_zone_mask, scaling_mask)
        local_mask = torch.logical_and(local_mask, grad_scores >= (grad_threshold * grad_ratio))
        selected_mask = local_mask if local_only else torch.logical_or(global_mask, local_mask)
        extra_mask = torch.logical_and(local_mask, grad_scores < grad_threshold)
        return selected_mask, extra_mask, grad_scores

    def _build_split_candidate_mask(self, grads, grad_threshold, scene_extent, zones3d, grad_ratio=0.5, local_only=False):
        n_init_points = self.gaussians.get_xyz.shape[0]
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        scaling_mask = torch.max(self.gaussians.get_scaling, dim=1).values > self.gaussians.percent_dense * scene_extent
        global_mask = torch.logical_and(padded_grad >= grad_threshold, scaling_mask)
        local_zone_mask = self.get_localized_points_mask(zones3d)
        local_mask = torch.logical_and(local_zone_mask, scaling_mask)
        local_mask = torch.logical_and(local_mask, padded_grad >= (grad_threshold * grad_ratio))
        selected_mask = local_mask if local_only else torch.logical_or(global_mask, local_mask)
        extra_mask = torch.logical_and(local_mask, padded_grad < grad_threshold)
        return selected_mask, extra_mask, padded_grad

    def _snapshot_gaussians(self):
        return {
            "base_n": int(self.gaussians.get_xyz.shape[0]),
            "xyz": self.gaussians._xyz.detach(),
            "features_dc": self.gaussians._features_dc.detach(),
            "features_rest": self.gaussians._features_rest.detach(),
            "opacity": self.gaussians._opacity.detach(),
            "scaling_param": self.gaussians._scaling.detach(),
            "scaling": self.gaussians.get_scaling.detach(),
            "rotation": self.gaussians._rotation.detach(),
        }

    def _densify_clone_from_mask(self, selected_mask, source_state):
        add_count = int(selected_mask.sum().item())
        if add_count == 0:
            return 0
        new_xyz = source_state["xyz"][selected_mask]
        new_features_dc = source_state["features_dc"][selected_mask]
        new_features_rest = source_state["features_rest"][selected_mask]
        new_opacities = source_state["opacity"][selected_mask]
        new_scaling = source_state["scaling_param"][selected_mask]
        new_rotation = source_state["rotation"][selected_mask]
        self.gaussians.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation)
        return add_count

    def _densify_split_from_mask(self, selected_mask, source_state, N=2):
        add_count = int(selected_mask.sum().item())
        if add_count == 0:
            return 0
        stds = source_state["scaling"][selected_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device=stds.device)
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(source_state["rotation"][selected_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + source_state["xyz"][selected_mask].repeat(N, 1)
        new_scaling = self.gaussians.scaling_inverse_activation(source_state["scaling"][selected_mask].repeat(N, 1) / (0.8 * N))
        new_rotation = source_state["rotation"][selected_mask].repeat(N, 1)
        new_features_dc = source_state["features_dc"][selected_mask].repeat(N, 1, 1)
        new_features_rest = source_state["features_rest"][selected_mask].repeat(N, 1, 1)
        new_opacity = source_state["opacity"][selected_mask].repeat(N, 1)
        self.gaussians.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation)
        tail_len = self.gaussians.get_xyz.shape[0] - source_state["base_n"]
        prune_filter = torch.cat((selected_mask, torch.zeros((tail_len,), device="cuda", dtype=torch.bool)))
        self.gaussians.prune_points(prune_filter)
        return add_count

    def points_addition(self, densify_grad_threshold,  size_threshold, viewpoint_cam, current_view_index, sampled_index, image, gt_image, add_in_center=False, error_function="diff", local_only=False, max_new_points=0, grad_ratio=0.5, max_points=0):
        if sampled_index < 0 or len(self.paired_views[current_view_index]) == 0:
            return 0
        current_view_points, referred_view_points, referred_view_index = self.paired_views[current_view_index][sampled_index]  
        error_map = get_errormap(image, gt_image, error_function)
        current_view_regions, referred_view_regions = get_paired_regions(error_map, current_view_points.cuda(), referred_view_points.cuda())
        zones3d = zones3d_projection(viewpoint_cam, self.cams[referred_view_index], current_view_regions, referred_view_regions)
        if len(zones3d) > 0:
            return self.lpm_densify_and_prune(
                densify_grad_threshold,
                0.005,
                self.extent,
                size_threshold,
                zones3d,
                local_only=local_only,
                max_new_points=max_new_points,
                grad_ratio=grad_ratio,
                max_points=max_points,
            )
        return 0
            

    
    def lpm_densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, zones3d, local_only=False, max_new_points=0, grad_ratio=0.5, max_points=0):  #
        grads = self.gaussians.xyz_gradient_accum /  self.gaussians.denom
        grads[grads.isnan()] = 0.0
        current_points = int(self.gaussians.get_xyz.shape[0])
        if max_points and int(max_points) > 0:
            room_left = max(0, int(max_points) - current_points)
            if room_left <= 0:
                return 0
            if int(max_new_points) <= 0:
                max_new_points = room_left
            else:
                max_new_points = min(int(max_new_points), room_left)

        added_count = 0
        extra_add_num = 0
        if len(zones3d) != 0:
            source_state = self._snapshot_gaussians()
            clone_mask, clone_extra_mask, clone_scores = self._build_clone_candidate_mask(
                grads,
                max_grad,
                extent,
                zones3d=zones3d,
                grad_ratio=grad_ratio,
                local_only=local_only,
            )
            split_mask, split_extra_mask, split_scores = self._build_split_candidate_mask(
                grads,
                max_grad,
                extent,
                zones3d=zones3d,
                grad_ratio=grad_ratio,
                local_only=local_only,
            )
            clone_mask, split_mask = self._allocate_point_budget(clone_mask, clone_scores, split_mask, split_scores, max_new_points)
            clone_added = self._densify_clone_from_mask(clone_mask, source_state)
            split_added = self._densify_split_from_mask(split_mask, source_state)
            added_count = clone_added + split_added
            # Only compensate for locally relaxed, lower-gradient additions.
            # When the caller already enforces a point budget, deleting one low-opacity
            # Gaussian for every added Gaussian turns densification into a zero-sum game
            # and prevents the model from ever growing enough capacity.
            extra_add_num = int(torch.sum(clone_extra_mask & clone_mask).item()) + int(torch.sum(split_extra_mask & split_mask).item())

        prune_mask = (self.gaussians.get_opacity < min_opacity).squeeze()
        if extra_add_num != 0:
            values, indices = torch.topk(self.gaussians._opacity.squeeze(), extra_add_num, dim=0, largest=False)
            extra_threshold = values[-1]
            extra_prune_mask = torch.where(self.gaussians._opacity.squeeze() <= extra_threshold, True, False)
            prune_mask = torch.logical_or(prune_mask, extra_prune_mask)
        if max_screen_size:
            big_points_vs = self.gaussians.max_radii2D > max_screen_size
            big_points_ws = self.gaussians.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)           
        self.gaussians.prune_points(prune_mask)
        torch.cuda.empty_cache()
        return added_count
        
    def points_calibration(self, densify_grad_threshold, viewpoint_cam, current_view_index, sampled_index, image, gt_image, error_function="diff"):
        current_view_points, referred_view_points, referred_view_index = self.paired_views[current_view_index][sampled_index]  
        error_map = get_errormap(image, gt_image, error_function)
        current_view_regions, referred_view_regions = get_paired_regions(error_map, current_view_points.cuda(), referred_view_points.cuda())
        zones3d = zones3d_projection(viewpoint_cam, self.cams[referred_view_index], current_view_regions, referred_view_regions)
        if len(zones3d) > 0:
            self.reset_localized_points(viewpoint_cam.camera_center, zones3d)
    
    def reset_localized_points(self, current_cam_pos, zones3d, top_ratio=0.7):        
        gs_xyz = self.gaussians._xyz
        gs_opacity = self.gaussians._opacity
        in_front_zones3d_mask, inside_zones3d_mask = get_points_in_cones(current_cam_pos, zones3d, gs_xyz, gs_opacity)
        # selected_pts_mask = mask2
        inside_zones_points_num = self.gaussians._opacity.squeeze()[inside_zones3d_mask].shape[0]
        if inside_zones_points_num != 0:
            k = int(inside_zones_points_num*top_ratio)
            values, indices = torch.topk(self.gaussians._opacity.squeeze()[inside_zones3d_mask], k, dim=0, largest=True) #
            if values.shape[0] != 0:
                reset_threshold = values[-1]
                reset_points_mask = torch.where(self.gaussians._opacity.squeeze() >= reset_threshold, True, False)
                reset_points_mask = torch.logical_and(in_front_zones3d_mask, reset_points_mask)
                self.gaussians._opacity[reset_points_mask] = inverse_sigmoid(0.01 * torch.ones((self.gaussians._opacity[reset_points_mask].shape[0], 1), device="cuda"))
    
    def get_localized_points_mask(self, regions):
        """Aggregate area calculations over multiple boxes."""
        n_init_points =  self.gaussians.get_xyz.shape[0]
        selected_pts_mask = torch.zeros(n_init_points, device="cuda", dtype=torch.bool)

        # Logical OR to accumulate points falling in any of the boxes
        for region in regions:
            selected_pts_mask = torch.logical_or(selected_pts_mask, self.get_points_mask_per_region(region))
            # selected_pts_mask |= get_region_points_mask(region)
        return selected_pts_mask

    def get_points_mask_per_region(self, region):
        xyz = self.gaussians.get_xyz #n,3
        selected_pts_maskx1 = torch.where(region[0]<xyz[:,0], True, False)
        selected_pts_maskx2 = torch.where(xyz[:,0]<region[3], True, False)  
        selected_pts_masky1 = torch.where(region[1]<xyz[:,1], True, False)
        selected_pts_masky2 = torch.where(xyz[:,1]<region[4], True, False)
        selected_pts_maskz1 = torch.where(region[2]<xyz[:,2], True, False)
        selected_pts_maskz2 = torch.where(xyz[:,2]<region[5], True, False)
        selected_pts_mask = torch.logical_and(selected_pts_maskx1, selected_pts_maskx2)
        selected_pts_mask = torch.logical_and(selected_pts_mask, selected_pts_masky1)
        selected_pts_mask = torch.logical_and(selected_pts_mask, selected_pts_masky2)
        selected_pts_mask = torch.logical_and(selected_pts_mask, selected_pts_maskz1)
        selected_pts_mask = torch.logical_and(selected_pts_mask, selected_pts_maskz2)
        return selected_pts_mask

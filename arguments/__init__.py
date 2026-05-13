from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, fill_none=False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15000
        self.densify_grad_threshold = 0.0002
        self.random_background = False
        self.reset_from_iter = 500
        self.reset_until_iter = 15000
        self.reset_interval = 100
        self.angle = 45
        super().__init__(parser, "Optimization Parameters")

class GroupingParams(ParamGroup):
    def __init__(self, parser):
        self.Grouping = False
        self.grouping_method = "Opacity-weighted"
        self.UTR_main = 0.8
        self.UTR_late = 0.7
        self.grouping_warmup_iter = 500
        self.grouping_from_iter = 16000
        self.grouping_late_from_iter = 22000
        self.grouping_until_iter = 23000
        self.grouping_interval_main = 500
        self.grouping_interval_late = 250
        self.regularization_mode = "dropout"
        self.protect_new_points_iters = 2500
        self.protect_opacity_ratio = 0.12
        self.protect_grad_ratio = 0.08
        self.opacity_noise_std = 0.08
        self.opacity_noise_min_factor = 0.85
        self.opacity_noise_max_factor = 1.15
        self.dropout_rate = 0.06
        self.dropout_opacity = 0.02
        self.significance_pruning = False
        self.significance_from_iter = 9000
        self.significance_until_iter = 12000
        self.significance_interval = 250
        self.significance_ema_decay = 0.90
        self.significance_protect_new_points_iters = 3200
        self.significance_protect_opacity_ratio = 0.17
        self.significance_protect_grad_ratio = 0.12
        self.significance_candidate_vis_max = 0.35
        self.significance_candidate_opacity_max = 0.055
        self.significance_candidate_alpha_max = 0.060
        self.significance_low_grad_ratio = 0.25
        self.significance_max_prune_per_iter = 0.015
        self.significance_weight_visibility = 0.30
        self.significance_weight_alpha = 0.35
        self.significance_weight_gradient = 0.20
        self.significance_weight_near = 0.15
        self.significance_min_points = 0
        self.local_densify_from_iter = 0
        self.max_new_points_per_densify = 0
        self.local_densify_grad_ratio = 0.5
        self.max_points = 0
        self.target_points = 0
        self.target_min_points = 0
        self.target_points_from_iter = 0
        self.target_points_until_iter = 0
        self.target_points_interval = 100
        self.target_points_max_prune_per_iter = 0.03
        self.recovery_from_iter = 0
        super().__init__(parser, "Grouping Parameters")

def get_combined_args(parser: ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)
    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        with open(cfgfilepath) as cfg_file:
            cfgfile_string = cfg_file.read()
    except TypeError:
        pass
    args_cfgfile = eval(cfgfile_string)
    merged_dict = vars(args_cfgfile).copy()
    for k, v in vars(args_cmdline).items():
        if v is not None:
            merged_dict[k] = v
    return Namespace(**merged_dict)

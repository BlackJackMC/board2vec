# Source: https://github.com/Nauhcnay/Deep-Sketch-Vectorization/tree/690a54840c20441b2900e3987388f334cd2cf2af
# Copyright (c) 2022 Nauhcnay. MIT License; see LICENSE.
from types import SimpleNamespace
import argparse
import torch
from .keypoint import PyramidalNet
from .udc import CNN_2d_resnet


def load_checkpoint_udf(filepath):
    torch.serialization.add_safe_globals([argparse.Namespace, SimpleNamespace])
    checkpoint = torch.load(filepath, map_location="cpu", weights_only=True)
    try:
        args_udf = SimpleNamespace(**checkpoint['param'])
    except BaseException:
        args_udf = checkpoint['param']
    args_udf = vars(args_udf)
    if "hourglass_input_channels" not in args_udf:
        args_udf["hourglass_input_channels"] = 64
    if "hourglass_channels" not in args_udf:
        args_udf["hourglass_channels"] = 96
    if "downsample_depth" not in args_udf:
        args_udf["downsample_depth"] = 3
    if "cardinality" not in args_udf:
        args_udf["cardinality"] = False
    args_udf = SimpleNamespace(**args_udf)
    loadmodel = PyramidalNet(
        n_classes=6,
        up_scale=args_udf.up_scale,
        hourglass_channels=args_udf.hourglass_channels,
        hourglass_input_channels=args_udf.hourglass_input_channels,
        downsample_depth=args_udf.downsample_depth,
        cardinality=args_udf.cardinality)
    loadmodel.load_state_dict(checkpoint['model_state_dict'])
    return loadmodel, args_udf

def load_checkpoint_ndc(filepath):
    torch.serialization.add_safe_globals([argparse.Namespace, SimpleNamespace])
    checkpoint = torch.load(filepath, map_location='cpu', weights_only=True)
    args_ndc = checkpoint['param']
    if isinstance(args_ndc, dict) == False:
        args_ndc = vars(args_ndc)
    if "noisy" not in args_ndc:
        args_ndc['noisy'] = False
    if "resnext_f" not in args_ndc:
        args_ndc['resnext_f'] = False
    if "resnext_i" not in args_ndc:
        args_ndc['resnext_i'] = False
    args_ndc = SimpleNamespace(**args_ndc)

    loadmodel = CNN_2d_resnet('cpu', channels=args_ndc.dims,
                              layers=args_ndc.layers,
                              multi_scale=args_ndc.msb,
                              batch_norm=args_ndc.bn,
                              drop_out=args_ndc.do,
                              coord_conv=args_ndc.coord,
                              noisy=args_ndc.noisy,
                              resnext_feature=args_ndc.resnext_f,
                              resnext_input=args_ndc.resnext_i)
    loadmodel.load_state_dict(checkpoint['model_state_dict'])
    return loadmodel, args_ndc
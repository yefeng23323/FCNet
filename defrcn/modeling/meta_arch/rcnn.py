import logging
import os
import pdb
import pickle
import cv2
import detectron2.data.detection_utils as utils
import numpy as np
import pandas as pd
import math
import torch
import torch.nn.functional as F
import torch.nn.init as init
from torchvision.transforms import Resize
from detectron2.modeling.backbone import build_backbone
from detectron2.modeling.postprocessing import detector_postprocess
from detectron2.modeling.proposal_generator import build_proposal_generator
from detectron2.structures import Boxes, ImageList, Instances, pairwise_iou
from detectron2.utils.logger import log_first_n
from detectron2.modeling.poolers import ROIPooler
from torch.autograd import Variable
from torch import nn
# from .gcn_module import GCN
from defrcn.modeling.roi_heads import build_roi_heads

from .build import META_ARCH_REGISTRY
from .gdl import AffineLayer, decouple_layer
from .outlook_attention import OutlookAttention
from defrcn.evaluation.archs import resnet101

# args = default_argument_parser().parse_args()

__all__ = ["GeneralizedRCNN"]


@META_ARCH_REGISTRY.register()
class GeneralizedRCNN(nn.Module):

    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.device = torch.device(cfg.MODEL.DEVICE)
        self.backbone = build_backbone(cfg)
        self._SHAPE_ = self.backbone.output_shape()
        self.proposal_generator = build_proposal_generator(cfg, self._SHAPE_)
        self.roi_heads = build_roi_heads(cfg, self._SHAPE_)
        self.normalizer = self.normalize_fn()
        self.affine_rpn = AffineLayer(num_channels=self._SHAPE_['res4'].channels, bias=True)
        self.affine_rcnn = AffineLayer(num_channels=self._SHAPE_['res4'].channels, bias=True)
        # self.fold = nn.Fold()
        self.register_buffer("pixel_mean", torch.Tensor(cfg.MODEL.PIXEL_MEAN).view(-1, 1, 1))
        self.register_buffer("pixel_std", torch.Tensor(cfg.MODEL.PIXEL_STD).view(-1, 1, 1))
        
        # self.rpn_channel_k_layer = nn.Linear(2048, 1)
        # init.normal_(self.rpn_channel_k_layer.weight, std=0.01)
        # init.constant_(self.rpn_channel_k_layer.bias, 0)   
        # self.avgpool = nn.AdaptiveAvgPool2d((H, W))  
        # self.conv = nn.Conv2d(256+512+1024, 1024, kernel_size=1, padding=0, stride=1)
        # self.conv1 = nn.Conv2d(256, 1024, kernel_size=1, padding=0, stride=1)
        # self.conv2 = nn.Conv2d(512, 1024, kernel_size=1, padding=0, stride=1)
        # self.gcn_module = GCN()
            
        self.to(self.device)
        
        self.base_dir = cfg.BASE_PROTOTYPE
        self.splitID = cfg.DATASETS.TRAIN[0][-1]
        self.in_features = cfg.MODEL.ROI_HEADS.IN_FEATURES
        self.base_dict = None
        self.gamma = 0.1
        
        if 'voc' in cfg.DATASETS.TRAIN[0]:
            self.train_dataset = 'voc'
        elif 'coco' in cfg.DATASETS.TRAIN[0]:
            self.train_dataset = 'coco'
        
        self.run_count = 0

        if cfg.MODEL.BACKBONE.FREEZE:
            for p in self.backbone.parameters():
                p.requires_grad = False
            print("froze backbone parameters")

        if cfg.MODEL.RPN.FREEZE:
            for p in self.proposal_generator.parameters():
                p.requires_grad = False
            print("froze proposal generator parameters")

        if cfg.MODEL.ROI_HEADS.FREEZE_FEAT:
            for p in self.roi_heads.res5.parameters():
                p.requires_grad = False
            print("froze roi_box_head parameters")
        
    def forward(self, batched_inputs):
        
        if not self.training:
            return self.inference(batched_inputs)
    
        assert "instances" in batched_inputs[0]
        gt_instances = [x["instances"].to(self.device) for x in batched_inputs]  
        proposal_losses, detector_losses, _, _ = self._forward_once_(batched_inputs, gt_instances)
        losses = {}
        losses.update(detector_losses)
        losses.update(proposal_losses)
        return losses

    def inference(self, batched_inputs):
        assert not self.training
        _, _, results, image_sizes = self._forward_once_(batched_inputs, gt_instances=None)
        processed_results = []
        for r, input, image_size in zip(results, batched_inputs, image_sizes):
            height = input.get("height", image_size[0])
            width = input.get("width", image_size[1])
            r = detector_postprocess(r, height, width)
            processed_results.append({"instances": r})
        return processed_results

    def _forward_once_(self, batched_inputs, gt_instances=None):
        
        images = self.preprocess_image(batched_inputs)
        features = self.backbone(images.tensor)
        """
        features.keys(): 'res2', 'res3', 'res4'
        'res2': [B, 256, H, W];
        'res3': [B, 512, H/2, W/2];
        'res4': [B, 1024, H/4, W/4]
        """
                 
        features_de_rpn = features
        if self.cfg.MODEL.RPN.ENABLE_DECOUPLE:
            scale = self.cfg.MODEL.RPN.BACKWARD_SCALE
            features_de_rpn = {k: self.affine_rpn(decouple_layer(features[k], scale)) for k in features}
            # features_de_rpn = {k: self.affine_rpn(decouple_layer(x, scale)) for k in features}
        proposals, proposal_losses = self.proposal_generator(images, features_de_rpn, gt_instances)

        features_de_rcnn = features 
        if self.cfg.MODEL.ROI_HEADS.ENABLE_DECOUPLE:
            scale = self.cfg.MODEL.ROI_HEADS.BACKWARD_SCALE
            features_de_rcnn = {k: self.affine_rcnn(decouple_layer(features[k], scale)) for k in features}
            # features_de_rcnn = {k: self.affine_rcnn(decouple_layer(x, scale)) for k in features}
        
        results, detector_losses = self.roi_heads(images, features_de_rcnn, proposals, gt_instances)  
        
        return proposal_losses, detector_losses, results, images.image_sizes
    
    def preprocess_image(self, batched_inputs):
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [self.normalizer(x) for x in images]
        images = ImageList.from_tensors(images, self.backbone.size_divisibility)
        return images

    def normalize_fn(self):
        assert len(self.cfg.MODEL.PIXEL_MEAN) == len(self.cfg.MODEL.PIXEL_STD)
        num_channels = len(self.cfg.MODEL.PIXEL_MEAN)
        pixel_mean = (torch.Tensor(
            self.cfg.MODEL.PIXEL_MEAN).to(self.device).view(num_channels, 1, 1))
        pixel_std = (torch.Tensor(
            self.cfg.MODEL.PIXEL_STD).to(self.device).view(num_channels, 1, 1))
        return lambda x: (x - pixel_mean) / pixel_std
    
# class PositionalEncoding(nn.Module):
#     "Implement the PE function."
#     def __init__(self, d_model=1024, max_len=49):
#         super(PositionalEncoding, self).__init__()
#         # Compute the positional encodings once in log space.
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0., max_len).unsqueeze(1)
#         div_term = torch.exp(torch.arange(0., d_model, 2) *
#                              -(math.log(10000.0) / float(d_model)))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         self.pe = Variable(pe.unsqueeze(0), requires_grad=False)

#     def forward(self, x):
#         x = x + self.pe.to(x.device)
#         return x

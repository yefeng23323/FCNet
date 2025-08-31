import logging
import pdb
from typing import Dict
import os
import pickle
# from .scr import SelfCorrelationComputation, SCR
import ipdb
import numpy as np
import torch
import math
import torch.nn.functional as F
import torch.nn.init as init
from detectron2.layers import ShapeSpec
from detectron2.modeling.backbone.resnet import BottleneckBlock, make_stage
from detectron2.modeling.box_regression import Box2BoxTransform
from detectron2.modeling.matcher import Matcher
from detectron2.modeling.poolers import ROIPooler
from detectron2.modeling.proposal_generator.proposal_utils import \
    add_ground_truth_to_proposals
from detectron2.modeling.sampling import subsample_labels
from detectron2.structures import Boxes, Instances, pairwise_iou
from detectron2.utils.events import get_event_storage
from detectron2.utils.registry import Registry
from torch import nn
from .gcn_module import GCN
from torch import distributions
from torch.autograd import Variable
from .box_head import build_box_head
from .fast_rcnn import (ROI_HEADS_OUTPUT_REGISTRY, FastRCNNOutputLayers,
                        FastRCNNOutputs)
from .clip import clip as CLIP
import torchvision.transforms as T


ROI_HEADS_REGISTRY = Registry("ROI_HEADS")
ROI_HEADS_REGISTRY.__doc__ = """
Registry for ROI heads in a generalized R-CNN model.
ROIHeads take feature maps and region proposals, and
perform per-region computation.

The registered object will be called with `obj(cfg, input_shape)`.
The call is expected to return an :class:`ROIHeads`.
"""

logger = logging.getLogger(__name__)


def build_roi_heads(cfg, input_shape):
    """
    Build ROIHeads defined by `cfg.MODEL.ROI_HEADS.NAME`.
    """
    name = cfg.MODEL.ROI_HEADS.NAME
    return ROI_HEADS_REGISTRY.get(name)(cfg, input_shape)


def select_foreground_proposals(proposals, bg_label):
    """
    Given a list of N Instances (for N images), each containing a `gt_classes` field,
    return a list of Instances that contain only instances with `gt_classes != -1 &&
    gt_classes != bg_label`.

    Args:
        proposals (list[Instances]): A list of N Instances, where N is the number of
            images in the batch.
        bg_label: label index of background class.

    Returns:
        list[Instances]: N Instances, each contains only the selected foreground instances.
        list[Tensor]: N boolean vector, correspond to the selection mask of
            each Instances object. True for selected instances.
    """
    assert isinstance(proposals, (list, tuple))
    assert isinstance(proposals[0], Instances)
    assert proposals[0].has("gt_classes")
    fg_proposals = []
    fg_selection_masks = []
    for proposals_per_image in proposals:
        gt_classes = proposals_per_image.gt_classes
        fg_selection_mask = (gt_classes != -1) & (gt_classes != bg_label)
        fg_idxs = fg_selection_mask.nonzero().squeeze(1)
        fg_proposals.append(proposals_per_image[fg_idxs])
        fg_selection_masks.append(fg_selection_mask)
    return fg_proposals, fg_selection_masks


class ROIHeads(torch.nn.Module):
    """
    ROIHeads perform all per-region computation in an R-CNN.

    It contains logic of cropping the regions, extract per-region features,
    and make per-region predictions.

    It can have many variants, implemented as subclasses of this class.
    """

    def __init__(self, cfg, input_shape: Dict[str, ShapeSpec]):
        super(ROIHeads, self).__init__()

        # fmt: off
        self.batch_size_per_image     = cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE
        self.positive_sample_fraction = cfg.MODEL.ROI_HEADS.POSITIVE_FRACTION
        self.test_score_thresh        = cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST
        self.test_nms_thresh          = cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST
        self.test_detections_per_img  = cfg.TEST.DETECTIONS_PER_IMAGE
        self.in_features              = cfg.MODEL.ROI_HEADS.IN_FEATURES
        self.num_classes              = cfg.MODEL.ROI_HEADS.NUM_CLASSES
        self.proposal_append_gt       = cfg.MODEL.ROI_HEADS.PROPOSAL_APPEND_GT
        self.feature_strides          = {k: v.stride for k, v in input_shape.items()}
        self.feature_channels         = {k: v.channels for k, v in input_shape.items()}
        self.cls_agnostic_bbox_reg    = cfg.MODEL.ROI_BOX_HEAD.CLS_AGNOSTIC_BBOX_REG
        self.smooth_l1_beta           = cfg.MODEL.ROI_BOX_HEAD.SMOOTH_L1_BETA
        # fmt: on

        # Matcher to assign box proposals to gt boxes
        self.proposal_matcher = Matcher(
            cfg.MODEL.ROI_HEADS.IOU_THRESHOLDS,
            cfg.MODEL.ROI_HEADS.IOU_LABELS,
            allow_low_quality_matches=False,
        )

        # Box2BoxTransform for bounding box regression
        self.box2box_transform = Box2BoxTransform(
            weights=cfg.MODEL.ROI_BOX_HEAD.BBOX_REG_WEIGHTS
        )

    def _sample_proposals(self, matched_idxs, matched_labels, gt_classes):
        """
        Based on the matching between N proposals and M groundtruth,
        sample the proposals and set their classification labels.

        Args:
            matched_idxs (Tensor): a vector of length N, each is the best-matched
                gt index in [0, M) for each proposal.
            matched_labels (Tensor): a vector of length N, the matcher's label
                (one of cfg.MODEL.ROI_HEADS.IOU_LABELS) for each proposal.
            gt_classes (Tensor): a vector of length M.

        Returns:
            Tensor: a vector of indices of sampled proposals. Each is in [0, N).
            Tensor: a vector of the same length, the classification label for
                each sampled proposal. Each sample is labeled as either a category in
                [0, num_classes) or the background (num_classes).
        """
        has_gt = gt_classes.numel() > 0
        # Get the corresponding GT for each proposal
        if has_gt:
            gt_classes = gt_classes[matched_idxs]
            # Label unmatched proposals (0 label from matcher) as background (label=num_classes)
            gt_classes[matched_labels == 0] = self.num_classes
            # Label ignore proposals (-1 label)
            gt_classes[matched_labels == -1] = -1
        else:
            gt_classes = torch.zeros_like(matched_idxs) + self.num_classes

        sampled_fg_idxs, sampled_bg_idxs = subsample_labels(
            gt_classes,
            self.batch_size_per_image,
            self.positive_sample_fraction,
            self.num_classes,
        )

        sampled_idxs = torch.cat([sampled_fg_idxs, sampled_bg_idxs], dim=0)
        return sampled_idxs, gt_classes[sampled_idxs]

    @torch.no_grad()
    def label_and_sample_proposals(self, proposals, targets):
        """
        Prepare some proposals to be used to train the ROI heads.
        It performs box matching between `proposals` and `targets`, and assigns
        training labels to the proposals.
        It returns `self.batch_size_per_image` random samples from proposals and groundtruth boxes,
        with a fraction of positives that is no larger than `self.positive_sample_fraction.

        Args:
            See :meth:`ROIHeads.forward`

        Returns:
            list[Instances]:
                length `N` list of `Instances`s containing the proposals
                sampled for training. Each `Instances` has the following fields:
                - proposal_boxes: the proposal boxes
                - gt_boxes: the ground-truth box that the proposal is assigned to
                  (this is only meaningful if the proposal has a label > 0; if label = 0
                   then the ground-truth box is random)
                Other fields such as "gt_classes" that's included in `targets`.
        """
        gt_boxes = [x.gt_boxes for x in targets]
        # Augment proposals with ground-truth boxes.
        # In the case of learned proposals (e.g., RPN), when training starts
        # the proposals will be low quality due to random initialization.
        # It's possible that none of these initial
        # proposals have high enough overlap with the gt objects to be used
        # as positive examples for the second stage components (box head,
        # cls head). Adding the gt boxes to the set of proposals
        # ensures that the second stage components will have some positive
        # examples from the start of training. For RPN, this augmentation improves
        # convergence and empirically improves box AP on COCO by about 0.5
        # points (under one tested configuration).
        if self.proposal_append_gt:
            proposals = add_ground_truth_to_proposals(gt_boxes, proposals)

        proposals_with_gt = []

        num_fg_samples = []
        num_bg_samples = []
        for proposals_per_image, targets_per_image in zip(proposals, targets):
            has_gt = len(targets_per_image) > 0
            match_quality_matrix = pairwise_iou(
                targets_per_image.gt_boxes, proposals_per_image.proposal_boxes
            )
            matched_idxs, matched_labels = self.proposal_matcher(
                match_quality_matrix
            )
            sampled_idxs, gt_classes = self._sample_proposals(
                matched_idxs, matched_labels, targets_per_image.gt_classes
            )

            # Set target attributes of the sampled proposals:
            proposals_per_image = proposals_per_image[sampled_idxs]
            proposals_per_image.gt_classes = gt_classes

            # We index all the attributes of targets that start with "gt_"
            # and have not been added to proposals yet (="gt_classes").
            if has_gt:
                sampled_targets = matched_idxs[sampled_idxs]
                # NOTE: here the indexing waste some compute, because heads
                # will filter the proposals again (by foreground/background,
                # etc), so we essentially index the data twice.
                for (
                    trg_name,
                    trg_value,
                ) in targets_per_image.get_fields().items():
                    if trg_name.startswith(
                        "gt_"
                    ) and not proposals_per_image.has(trg_name):
                        proposals_per_image.set(
                            trg_name, trg_value[sampled_targets]
                        )
            else:
                gt_boxes = Boxes(
                    targets_per_image.gt_boxes.tensor.new_zeros(
                        (len(sampled_idxs), 4)
                    )
                )
                proposals_per_image.gt_boxes = gt_boxes

            num_bg_samples.append(
                (gt_classes == self.num_classes).sum().item()
            )
            num_fg_samples.append(gt_classes.numel() - num_bg_samples[-1])
            proposals_with_gt.append(proposals_per_image)

        # Log the number of fg/bg samples that are selected for training ROI heads
        storage = get_event_storage()
        storage.put_scalar("roi_head/num_fg_samples", np.mean(num_fg_samples))
        storage.put_scalar("roi_head/num_bg_samples", np.mean(num_bg_samples))

        return proposals_with_gt

    def forward(self, images, features, proposals, targets=None):
        """
        Args:
            images (ImageList):
            features (dict[str: Tensor]): input data as a mapping from feature
                map name to tensor. Axis 0 represents the number of images `N` in
                the input data; axes 1-3 are channels, height, and width, which may
                vary between feature maps (e.g., if a feature pyramid is used).
            proposals (list[Instances]): length `N` list of `Instances`s. The i-th
                `Instances` contains object proposals for the i-th input image,
                with fields "proposal_boxes" and "objectness_logits".
            targets (list[Instances], optional): length `N` list of `Instances`s. The i-th
                `Instances` contains the ground-truth per-instance annotations
                for the i-th input image.  Specify `targets` during training only.
                It may have the following fields:
                - gt_boxes: the bounding box of each instance.
                - gt_classes: the label for each instance with a category ranging in [0, #class].

        Returns:
            results (list[Instances]): length `N` list of `Instances`s containing the
                detected instances. Returned during inference only; may be []
                during training.
            losses (dict[str: Tensor]): mapping from a named loss to a tensor
                storing the loss. Used during training only.
        """
        raise NotImplementedError()

@ROI_HEADS_REGISTRY.register()
class Res5ROIHeads(ROIHeads):
    """
    The ROIHeads in a typical "C4" R-CNN model, where the heads share the
    cropping and the per-region feature computation by a Res5 block.
    """

    def __init__(self, cfg, input_shape):
        super().__init__(cfg, input_shape)

        assert len(self.in_features) == 1

        # fmt: off
        pooler_resolution = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION
        # pooler_resolution1 = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION1
        # pooler_resolution2 = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION2
        # pooler_resolution3 = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION3
        pooler_type       = cfg.MODEL.ROI_BOX_HEAD.POOLER_TYPE
        pooler_scales     = (1.0 / self.feature_strides[self.in_features[0]], )
        sampling_ratio    = cfg.MODEL.ROI_BOX_HEAD.POOLER_SAMPLING_RATIO
        # fmt: on
        assert not cfg.MODEL.KEYPOINT_ON
        
        self.pooler = ROIPooler(
            output_size=pooler_resolution,
            scales=pooler_scales,
            sampling_ratio=sampling_ratio,
            pooler_type=pooler_type
        )
        
        self.cfg = cfg
        self.gcn_model = GCN()
        self.res5, out_channels = self._build_res5_block(cfg)
        output_layer = cfg.MODEL.ROI_HEADS.OUTPUT_LAYER
        self.box_predictor = ROI_HEADS_OUTPUT_REGISTRY.get(output_layer)(
            cfg, out_channels, self.num_classes, self.cls_agnostic_bbox_reg
        )
        if 'shot' in cfg.OUTPUT_DIR:
            self.shots = int(cfg.OUTPUT_DIR.split('shot')[0][-1])
        # self.alpha = nn.Parameter(torch.zeros(1), requires_grad=True)
        if 'voc' in cfg.OUTPUT_DIR:
            self.voc = True
        else:
            self.voc = False
        self.base_dir = cfg.BASE_PROTOTYPE
        self.splitID = 1
        self.device = torch.device(cfg.MODEL.DEVICE)
        self.warm = 0.1 * cfg.SOLVER.MAX_ITER
        self.num_sample = 100
        self.memo_samples = self.num_sample * self.num_classes
        self.model, self.preprocess = CLIP.load("defrcn/modeling/roi_heads/ViT-B-32.pt", self.device)
        # self.model, self.preprocess = CLIP.load("defrcn/modeling/roi_heads/RN101.pt", self.device)
        # self.model, self.preprocess = CLIP.load("defrcn/modeling/roi_heads/ViT-L-14.pt", self.device)
        
        # CLIP fuse weight
        self.reScore_weight = 1.0
        # Loss fuse weight lamada
        self.augment_weight = 0.5
        self.topk = 20
        self.register_buffer("sampled", torch.zeros(self.memo_samples, out_channels))
        
        self.sampled.require_grad = True
        
    
    def _base_roi_pooling(self, features, boxes):
        box_features = self.pooler(features, boxes)
        return box_features

    def _build_res5_block(self, cfg):
        # fmt: off
        stage_channel_factor = 2 ** 3  # res5 is 8x res2
        num_groups           = cfg.MODEL.RESNETS.NUM_GROUPS
        width_per_group      = cfg.MODEL.RESNETS.WIDTH_PER_GROUP
        bottleneck_channels  = num_groups * width_per_group * stage_channel_factor
        out_channels         = cfg.MODEL.RESNETS.RES2_OUT_CHANNELS * stage_channel_factor
        stride_in_1x1        = cfg.MODEL.RESNETS.STRIDE_IN_1X1
        norm                 = cfg.MODEL.RESNETS.NORM
        assert not cfg.MODEL.RESNETS.DEFORM_ON_PER_STAGE[-1], \
            "Deformable conv is not yet supported in res5 head."
        # fmt: on

        blocks = make_stage(
            BottleneckBlock,
            3,
            first_stride=2,
            in_channels=out_channels // 2,
            bottleneck_channels=bottleneck_channels,
            out_channels=out_channels,
            num_groups=num_groups,
            norm=norm,
            stride_in_1x1=stride_in_1x1,
        )
        return nn.Sequential(*blocks), out_channels

    # def object_aug(self, x, channel_gamma):
    #     b, c, h, w = x.size()
    #     x1 = x.view(b, c, -1).permute(0, 2, 1)  # b, h*w, c
    #     x1 = PositionalEncoding(max_len=h*w)(x1)  # b, h*w, c
    #     w_e = self.rpn_channel_k_layer(x1)  # b, h*w, 1
    #     w_e = F.softmax(w_e, dim=1)
    #     support_channel_global = torch.bmm(w_e.transpose(1, 2), x1)
    #     x1 = x1 + channel_gamma * F.leaky_relu(support_channel_global)
    #     return x1.permute(0, 2, 1).view(b, c, h, w)
    
    def _base_shared_roi_transform(self, features, boxes):
        x = self.pooler(features, boxes)
        return self.res5(x)
    
    def _shared_roi_transform(self, features, boxes):
        
        x = self.pooler(features, boxes)   
        x = self.res5(x)
                        
        return x
    
    def pro2rsample_graph(self, proposals, rsamples):
        
        features = torch.cat([proposals, rsamples], dim=0)
        b = features.size(0)
        
        dot_product = torch.mm(features, torch.transpose(features, 0, 1))
        len_vec = torch.unsqueeze(torch.sqrt(torch.sum(features * features, dim=1)), dim=0)
        len_mat = torch.mm(torch.transpose(len_vec, 0, 1), len_vec)
        cos_sim = dot_product / len_mat / b
        
        features_new = torch.mm(F.softmax(cos_sim, dim=1), features) + features
        return features_new[:len(proposals)]
    
    def pro2base_graph(self, proposal_x, base_features):
        
        len_sum = len(proposal_x) + len(base_features)
        adj_mat = torch.zeros((len_sum, len_sum), dtype=torch.float)
              
        adj_mat[:len(proposal_x), len(proposal_x):len_sum] = float(1) / len(proposal_x)
        adj_mat[len(proposal_x):len_sum, :len(proposal_x)] = float(1) / len(proposal_x)   

        pro_base_feature = torch.cat([proposal_x, base_features], dim=0)
        features_gcn = self.gcn_model(pro_base_feature, adj_mat)
            
        return features_gcn[:len(proposal_x), :]


    def forward(self, images, features, proposals, targets=None):
        """
        See :class:`ROIHeads.forward`.
        """
        # del images
        if self.training:
            proposals = self.label_and_sample_proposals(proposals, targets)  # list-16
        del targets
        
        # load baseFeatures
        if self.voc:
            base_path = os.path.join(self.base_dir, 'cluster_Basefeatures_S{}.pkl'.format(self.splitID))
        else:
            base_path = os.path.join(self.base_dir, 'cluster_Basefeatures.pkl')   
                 
        num_pps_per_images = [0]
        for p in proposals:
            num_pps_per_images.append(num_pps_per_images[-1] + len(p.proposal_boxes))
            
        proposal_boxes = [x.proposal_boxes for x in proposals]
        box_features = self._shared_roi_transform(    # 4043
            [features[f] for f in self.in_features], proposal_boxes
        )                   
        # self.base_dir = '/home/ubuntu/FSOD_DeFRCN/checkpoints/voc/2_3090_fc2048/defrcn_det_r101_base1'
        
        # base_path = '/home/ubuntu/FSOD_DeFRCN/checkpoints/voc/2_3090_fc2048/defrcn_det_r101_base1/cluster_Basefeatures_S1.pkl'
        base_features = None
        if os.path.exists(base_path):
            with open(base_path, 'rb') as f:
                base_features = pickle.load(f)
                base_features = base_features.to(self.device)
        
        # load baseDistribution
        if self.voc:
            dist_path = os.path.join(self.base_dir, 'baseDistribution_S{}.pkl'.format(self.splitID))
        else:
            dist_path = os.path.join(self.base_dir, 'baseDistribution.pkl')
        
        # dist_path = '/home/ubuntu/FSOD_DeFRCN/checkpoints/voc/2_3090_fc2048/defrcn_det_r101_base1/baseDistribution_S1.pkl'
        distribution_dict = None
        base_mean, base_std = [], []
        if os.path.exists(dist_path):
            with open(dist_path, 'rb') as f:
                distribution_dict = pickle.load(f)
                distribution_dict = distribution_dict
            for cls in distribution_dict:
                base_mean.append(distribution_dict[cls]['mean'])
                base_std.append(distribution_dict[cls]['var'])
                
            base_mean = torch.tensor(np.stack(base_mean, axis=0)).to(self.device)
            base_std = torch.tensor(np.stack(base_std, axis=0)).to(self.device)
 
        # box_features --> 4-dim
        feature_pooled = box_features.mean(dim=[2, 3])  # pooled to 1x1   feature_pooled --> 2-dim
        feature_pooled_cls = feature_pooled
        
        if self.training:
            storage = get_event_storage()
                
        if (not self.training) or (storage.iter >= self.warm) or (base_features is not None):
            s_proposals_idx = []
            # if os.path.exists(base_path):
            transform = T.ToPILImage()
            
            batch = len(proposals)                        
            crop_proposals = []
            topk = self.topk
            for img_i in range(batch):
                topk_i = torch.topk(proposals[img_i].objectness_logits, topk).indices
                for idx in torch.sort(topk_i).values:
                    proposal = proposal_boxes[img_i][idx.item()].tensor.int()
                    proposal = proposal.squeeze()
                    if proposal[1] == proposal[3]:
                        proposal[1] += 1
                    if proposal[0] == proposal[2]:
                        proposal[0] += 1
                    try:
                        crop_proposals.append(transform(images[img_i][:, proposal[1]: proposal[3], proposal[0]: proposal[2]]))
                    except:
                        pdb.set_trace()
                topk_i = (torch.sort(topk_i).values + num_pps_per_images[img_i]).tolist()
                for i in topk_i:
                    s_proposals_idx.append(i)
                            
            # Text Preparation
            prompt_ensemble = ['a photo of a ', 
                               'a photo of a clear ',
                               'a clear photo of a ']   
            text_prompt = []
            if self.voc:
                novel_class_name = {
                    1: ["bird", "bus", "cow", "motorbike", "sofa"],
                    2: ["aeroplane", "bottle", "cow", "horse", "sofa"],
                    3: ["boat", "cat", "motorbike", "sheep", "sofa"],
                }
                                
                for cls in novel_class_name[self.splitID]:
                    text_prompt.append('a photo of a ' + cls)
            else:
                novel_class_name = ["person", "bicycle", "car", "motorcycle", "airplane",
                                    "bus", "train", "boat", "bird", "cat", "dog", "horse",
                                    "sheep", "cow", "bottle", "chair", "couch", 
                                    "potted plant", "dining table", "tv"]
                for cls in novel_class_name:
                    text_prompt.append('a photo of a ' + cls)
                    
                # text_prompt.append(prompt_ensemble[random.randint(0, len(prompt_ensemble)-1)] + cls)     
            # else:
            #     base_class_name = {
            #         1: ["aeroplane", "bicycle", "boat", "bottle", "car",
            #             "cat", "chair", "diningtable", "dog", "horse",
            #             "person", "pottedplant", "sheep", "train", "tvmonitor"],
            #         2: ["bicycle", "bird", "boat", "bus", "car",
            #             "cat", "chair", "diningtable", "dog", "motorbike",
            #             "person", "pottedplant", "sheep", "train", "tvmonitor"],
            #         3: ["aeroplane", "bicycle", "bird", "bottle", "bus",
            #             "car", "chair", "cow", "diningtable", "dog",
            #             "horse", "person", "pottedplant", "train", "tvmonitor"],
            #     }
            
            #     for cls in base_class_name[self.splitID]:
            #         text_prompt.append('a photo of a ' + cls)             
                        
            # CLIP Model preparation
            text = CLIP.tokenize(text_prompt).to(self.device)
                    # # Probs threshold
                    # p_threshold = 0.96
                        
            images_clip = torch.cat([self.preprocess(pps).unsqueeze(0) for pps in crop_proposals], dim=0).to(self.device)
            # CLIP
            with torch.no_grad():
                logits_images, _  = self.model(images_clip, text)
                probs = logits_images.softmax(dim=-1)  
                
            
        if 'shot' in self.cfg.OUTPUT_DIR:
            if base_features is not None:
                feature_pooled_cls = self.pro2base_graph(proposal_x=feature_pooled_cls, base_features=base_features)              
            
            # # if self.training:
            # s_proposals_idx = []
            #     # if os.path.exists(base_path):
            # transform = T.ToPILImage()
                    
            # batch = len(proposals)
            # num_pps = len(proposal_boxes[0])
                    
            # crop_proposals = []
            # topk = self.topk
            # for img_i in range(batch):
            #     topk_i = torch.topk(proposals[img_i].objectness_logits, topk).indices
            #     for idx in torch.sort(topk_i).values:
            #         proposal = proposal_boxes[img_i][idx.item()].tensor.int()
            #         proposal = proposal.squeeze()
            #         crop_proposals.append(transform(images[img_i][:, proposal[1]: proposal[3], proposal[0]: proposal[2]]))
            #     topk_i = (torch.sort(topk_i).values + num_pps * img_i).tolist()
            #     for i in topk_i:
            #         s_proposals_idx.append(i)
                        
            # # Text Preparation
            # # prompt_ensemble = ['a photo of a ', 
            # #                    'a photo of a clear ',
            # #                    'a clear photo of a ']   
                     
            # novel_class_name = {
            #     1: ["bird", "bus", "cow", "motorbike", "sofa"],
            #     2: ["aeroplane", "bottle", "cow", "horse", "sofa"],
            #     3: ["boat", "cat", "motorbike", "sheep", "sofa"],
            # }
            # text_prompt = []
            # for cls in novel_class_name[self.splitID]:
            #     text_prompt.append('a photo of a ' + cls)      
            #     # text_prompt.append(prompt_ensemble[random.randint(0, len(prompt_ensemble)-1)] + cls)      
                    
            # # CLIP Model preparation
            # text = CLIP.tokenize(text_prompt).to(self.device)
            #     # # Probs threshold
            #     # p_threshold = 0.96
                    
            # images_clip = torch.cat([self.preprocess(pps).unsqueeze(0) for pps in crop_proposals], dim=0).to(self.device)
            # # CLIP
            # with torch.no_grad():
            #     logits_images, _  = self.model(images_clip, text)
            #     probs = logits_images.softmax(dim=-1)   
                            
            # Load base-distribution -> mean & std
            if self.training:
                gt_classes = []
                for i in range(len(proposal_boxes)):
                    gt_classes.append(proposals[i].gt_classes)
                gt_classes = torch.cat(gt_classes)
                uniq_c = torch.unique(gt_classes)
                new_features, new_classes = [], []
            
                for c in uniq_c[:-1]:
                    # novel class c -> feature_pooled
                    index_c = torch.where(gt_classes == c)[0].tolist()
                        
                    feature_pooled_c = feature_pooled[index_c]

                    c_mean = feature_pooled_c.mean(dim=0)  # (2048, )
                    c_std = feature_pooled_c.var(dim=0)  # (2048, )
                            
                    # calculate the distance between novel_mean and base_mean
                    dist_c = torch.norm(c_mean[None,:] - base_mean, p=2, dim=1)  # (60, )
                    # _, index = dist_c.sort()
                    dist_c = -dist_c
                    w_lst = torch.softmax(dist_c.unsqueeze(0), dim=1)[0].to(self.device)  # (60, )
                       
                    # selected_std = base_std[index[:1]]  # mean of top-1 base_std -> std

                    calibrated_std = w_lst.matmul(base_std).squeeze()  # [2048]  
                    # calibrated_std = selected_std
                    calibrated_mean = c_mean
                            
                    univariate_normal_dists = distributions.normal.Normal(calibrated_mean, scale=torch.sqrt(calibrated_std))
                    # sample new features from new distribution
                    c_rsample_features = univariate_normal_dists.rsample((self.num_sample, ))
                    # new labels for new examples
                    c_rsample_features = c_rsample_features.squeeze()
                    c_rsample_classes = gt_classes.new_full((self.num_sample, ), c)

                    new_features.append(c_rsample_features)
                    new_classes.append(c_rsample_classes)

                    if storage.iter >= self.warm:  
                        sample_selected = self.sampled[c * self.num_sample: (c + 1) * self.num_sample].clone()
                        # intra-class feature calibration
                        feature_pooled_cls[index_c] = self.pro2rsample_graph(feature_pooled_cls[index_c], c_rsample_features)
                        new_features.append(sample_selected.detach())
                        new_classes.append(c_rsample_classes)

                    select_num = int(0.1 * self.num_sample)
                    # # select_num = 1
                    indx = torch.randint(low=0, high=self.num_sample-1, size=(select_num,)).to(self.device)
                    indx_2 = torch.randint(low=c * self.num_sample, high=(c + 1) * self.num_sample, size=(select_num,))
                    self.sampled[indx_2] = torch.index_select(c_rsample_features, dim=0, index=indx)
                    
                
                if len(new_features) == 0:
                    loss_cls_score_aug = feature_pooled_cls.new_full((1,), 0).mean()
                else:
                    new_features.append(feature_pooled)
                    new_classes.append(gt_classes)
                    new_features, new_classes = torch.cat(new_features), torch.cat(new_classes)

                    pred_class_logits_aug, _ = self.box_predictor(new_features, new_features)
                    loss_cls_score_aug = F.cross_entropy(pred_class_logits_aug, new_classes, reduction='mean')
            
        pred_class_logits, pred_proposal_deltas = self.box_predictor(feature_pooled, feature_pooled_cls)
    #   #  clip  
    #     ca_logits = torch.zeros_like(pred_class_logits)
    #     if os.path.exists(base_path):
    #         probs_ca = torch.cat((probs, torch.zeros(len(probs), 1).to(self.device)), dim=1)
    #         for i, id in enumerate(s_proposals_idx):
    #             try:
    #                 logitMax, logitMin = torch.max(pred_class_logits[id, :self.num_classes]), torch.min(pred_class_logits[id, :self.num_classes])
    #             except:
    #                 pdb.set_trace()
    #             ca_logits[id, :self.num_classes] = probs_ca[i, :self.num_classes] * logitMax + (1 - probs_ca[i, :self.num_classes]) * logitMin
    #             ca_logits[id, self.num_classes] = pred_class_logits[id, self.num_classes]
        
    #     # CLIP calibration
    #     pred_class_logits = self.reScore_weight * pred_class_logits + (1 - self.reScore_weight) * ca_logits
        # del feature_pooled            
        pred_class_logits = self.reScore_weight * pred_class_logits  
        outputs = FastRCNNOutputs(
            self.box2box_transform,
            pred_class_logits,
            pred_proposal_deltas,
            proposals,
            self.smooth_l1_beta,
        )
        
        if self.training:
            del features
            losses = outputs.losses()
            
            if base_features is not None:
                losses.update({"loss_cls_score_aug": loss_cls_score_aug * self.augment_weight})  
            return [], losses
        else:
            pred_instances, _ = outputs.inference(
                self.test_score_thresh,
                self.test_nms_thresh,
                self.test_detections_per_img,
            )
            return pred_instances, {}



# @ROI_HEADS_REGISTRY.register()
# class Res5ROIHeads(ROIHeads):
#     """
#     The ROIHeads in a typical "C4" R-CNN model, where the heads share the
#     cropping and the per-region feature computation by a Res5 block.
#     """

#     def __init__(self, cfg, input_shape):
#         super().__init__(cfg, input_shape)

#         assert len(self.in_features) == 1

#         # fmt: off
#         pooler_resolution = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION
#         # pooler_resolution1 = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION1
#         # pooler_resolution2 = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION2
#         # pooler_resolution3 = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION3
#         pooler_type       = cfg.MODEL.ROI_BOX_HEAD.POOLER_TYPE
#         pooler_scales     = (1.0 / self.feature_strides[self.in_features[0]], )
#         sampling_ratio    = cfg.MODEL.ROI_BOX_HEAD.POOLER_SAMPLING_RATIO
#         # fmt: on
#         assert not cfg.MODEL.KEYPOINT_ON
        
#         self.pooler = ROIPooler(
#             output_size=pooler_resolution,
#             scales=pooler_scales,
#             sampling_ratio=sampling_ratio,
#             pooler_type=pooler_type
#         )
        
#         self.cfg = cfg
#         self.gcn_model = GCN()
#         self.res5, out_channels = self._build_res5_block(cfg)
#         output_layer = cfg.MODEL.ROI_HEADS.OUTPUT_LAYER
#         self.box_predictor = ROI_HEADS_OUTPUT_REGISTRY.get(output_layer)(
#             cfg, out_channels, self.num_classes, self.cls_agnostic_bbox_reg
#         )
#         if 'shot' in cfg.OUTPUT_DIR:
#             self.shots = int(cfg.OUTPUT_DIR.split('shot')[0][-1])
#         # self.alpha = nn.Parameter(torch.zeros(1), requires_grad=True)
#         if 'voc' in cfg.OUTPUT_DIR:
#             self.voc = True
#         else:
#             self.voc = False
#         self.base_dir = cfg.BASE_PROTOTYPE
#         self.splitID = 1
#         self.device = torch.device(cfg.MODEL.DEVICE)
#         self.warm = 0.1 * cfg.SOLVER.MAX_ITER
#         # self.max_warm = 0.9 * cfg.SOLVER.MAX_ITER
#         # self.buffer_rsample = dict()
#         self.num_sample = 100
#         # self.num_features = 512
#         self.memo_samples = self.num_sample * self.num_classes
#         # self.memo_feature = self.num_features * self.num_classes
        
#         self.register_buffer("sampled", torch.zeros(self.memo_samples, out_channels))
#         # self.register_buffer("memo_features", torch.zeros(self.memo_len, out_channels))
        
#         self.sampled.require_grad = True
    
    
#     def _base_roi_pooling(self, features, boxes):
#         box_features = self.pooler(features, boxes)
#         return box_features

#     def _build_res5_block(self, cfg):
#         # fmt: off
#         stage_channel_factor = 2 ** 3  # res5 is 8x res2
#         num_groups           = cfg.MODEL.RESNETS.NUM_GROUPS
#         width_per_group      = cfg.MODEL.RESNETS.WIDTH_PER_GROUP
#         bottleneck_channels  = num_groups * width_per_group * stage_channel_factor
#         out_channels         = cfg.MODEL.RESNETS.RES2_OUT_CHANNELS * stage_channel_factor
#         stride_in_1x1        = cfg.MODEL.RESNETS.STRIDE_IN_1X1
#         norm                 = cfg.MODEL.RESNETS.NORM
#         assert not cfg.MODEL.RESNETS.DEFORM_ON_PER_STAGE[-1], \
#             "Deformable conv is not yet supported in res5 head."
#         # fmt: on

#         blocks = make_stage(
#             BottleneckBlock,
#             3,
#             first_stride=2,
#             in_channels=out_channels // 2,
#             bottleneck_channels=bottleneck_channels,
#             out_channels=out_channels,
#             num_groups=num_groups,
#             norm=norm,
#             stride_in_1x1=stride_in_1x1,
#         )
#         return nn.Sequential(*blocks), out_channels

#     # def object_aug(self, x, channel_gamma):
#     #     b, c, h, w = x.size()
#     #     x1 = x.view(b, c, -1).permute(0, 2, 1)  # b, h*w, c
#     #     x1 = PositionalEncoding(max_len=h*w)(x1)  # b, h*w, c
#     #     w_e = self.rpn_channel_k_layer(x1)  # b, h*w, 1
#     #     w_e = F.softmax(w_e, dim=1)
#     #     support_channel_global = torch.bmm(w_e.transpose(1, 2), x1)
#     #     x1 = x1 + channel_gamma * F.leaky_relu(support_channel_global)
#     #     return x1.permute(0, 2, 1).view(b, c, h, w)
    
#     def _base_shared_roi_transform(self, features, boxes):
#         x = self.pooler(features, boxes)
#         return self.res5(x)
    
#     def _shared_roi_transform(self, features, boxes):
        
#         x = self.pooler(features, boxes)   
#         x = self.res5(x)
                        
#         return x
    
#     def pro2rsample_graph(self, proposals, rsamples):
        
#         features = torch.cat([proposals, rsamples], dim=0)
#         b = features.size(0)
        
#         dot_product = torch.mm(features, torch.transpose(features, 0, 1))
#         len_vec = torch.unsqueeze(torch.sqrt(torch.sum(features * features, dim=1)), dim=0)
#         len_mat = torch.mm(torch.transpose(len_vec, 0, 1), len_vec)
#         cos_sim = dot_product / len_mat / b
        
#         features_new = torch.mm(F.softmax(cos_sim, dim=1), features) + features
#         return features_new[:len(proposals)]
    
#     def pro2base_graph(self, proposal_x, base_features):
        
#         len_sum = len(proposal_x) + len(base_features)
#         adj_mat = torch.zeros((len_sum, len_sum), dtype=torch.float)
              
#         adj_mat[:len(proposal_x), len(proposal_x):len_sum] = float(1) / len(proposal_x)
#         adj_mat[len(proposal_x):len_sum, :len(proposal_x)] = float(1) / len(proposal_x)   

#         pro_base_feature = torch.cat([proposal_x, base_features], dim=0)
#         features_gcn = self.gcn_model(pro_base_feature, adj_mat)
            
#         return features_gcn[:len(proposal_x), :]             

#     # def forward(self, images, features, proposals, targets=None):
#     #     """
#     #     See :class:`ROIHeads.forward`.
#     #     """
#     #     del images

#     #     if self.training:
#     #         proposals = self.label_and_sample_proposals(proposals, targets)
#     #     del targets

#     #     proposal_boxes = [x.proposal_boxes for x in proposals]
#     #     box_features = self._shared_roi_transform(
#     #         [features[f] for f in self.in_features], proposal_boxes
#     #     )
#     #     feature_pooled = box_features.mean(dim=[2, 3])  # pooled to 1x1
#     #     pred_class_logits, pred_proposal_deltas = self.box_predictor(
#     #         feature_pooled, feature_pooled
#     #     )
#     #     del feature_pooled

#     #     outputs = FastRCNNOutputs(
#     #         self.box2box_transform,
#     #         pred_class_logits,
#     #         pred_proposal_deltas,
#     #         proposals,
#     #         self.smooth_l1_beta,
#     #     )

#     #     if self.training:
#     #         del features
#     #         losses = outputs.losses()
#     #         return [], losses
#     #     else:
#     #         pred_instances, _ = outputs.inference(
#     #             self.test_score_thresh,
#     #             self.test_nms_thresh,
#     #             self.test_detections_per_img,
#     #         )
#     #         return pred_instances, {}


#     def forward(self, images, features, proposals, targets=None):
#         """
#         See :class:`ROIHeads.forward`.
#         """
#         del images
#         if self.training:
#             proposals = self.label_and_sample_proposals(proposals, targets)
#         del targets
        
#         proposal_boxes = [x.proposal_boxes for x in proposals]
#         box_features = self._shared_roi_transform(
#             [features[f] for f in self.in_features], proposal_boxes
#         )
        
#         # self.base_dir = '/home/ubuntu/FSOD_DeFRCN/checkpoints/voc/2_3090_fc2048/defrcn_det_r101_base1'
        
#         if self.voc:
#             base_path = os.path.join(self.base_dir, 'cluster_Basefeatures_S{}.pkl'.format(self.splitID))
#         else:
#             base_path = os.path.join(self.base_dir, 'cluster_Basefeatures.pkl')
        
#         # base_path = '/home/ubuntu/FSOD_DeFRCN/checkpoints/voc/2_3090_fc2048/defrcn_det_r101_base1/cluster_Basefeatures_S1.pkl'
#         base_features = None
#         if os.path.exists(base_path):
#             with open(base_path, 'rb') as f:
#                 base_features = pickle.load(f)
#                 base_features = base_features.to(self.device)
        
#         if self.voc:
#             dist_path = os.path.join(self.base_dir, 'baseDistribution_S{}.pkl'.format(self.splitID))
#         else:
#             dist_path = os.path.join(self.base_dir, 'baseDistribution.pkl')
        
#         # dist_path = '/home/ubuntu/FSOD_DeFRCN/checkpoints/voc/2_3090_fc2048/defrcn_det_r101_base1/baseDistribution_S1.pkl'
#         distribution_dict = None
#         base_mean, base_std = [], []
#         if os.path.exists(dist_path):
#             with open(dist_path, 'rb') as f:
#                 distribution_dict = pickle.load(f)
#                 distribution_dict = distribution_dict
#             for cls in distribution_dict:
#                 base_mean.append(distribution_dict[cls]['mean'])
#                 base_std.append(distribution_dict[cls]['var'])
        
#         # pdb.set_trace()
        
#         base_mean = torch.tensor(np.stack(base_mean, axis=0)).to(self.device)
#         base_std = torch.tensor(np.stack(base_std, axis=0)).to(self.device)
        
 
#         # box_features --> 4-dim
#         feature_pooled = box_features.mean(dim=[2, 3])  # pooled to 1x1   feature_pooled --> 2-dim
#         feature_pooled_cls = feature_pooled
        
#         if self.training:
#             storage = get_event_storage()
#         if 'shot' in self.cfg.OUTPUT_DIR:
#             if base_features is not None:
#                 feature_pooled_cls = self.pro2base_graph(proposal_x=feature_pooled_cls, base_features=base_features)

#             if self.training:
#             # Load base-distribution -> mean & std
#                 gt_classes = []
#                 for i in range(len(proposals)):
#                     gt_classes.append(proposals[i].gt_classes)
#                 gt_classes = torch.cat(gt_classes)
#                 uniq_c = torch.unique(gt_classes)
                
#                 new_features, new_classes = [], []
                        
#                 for c in uniq_c[:-1]:
#                     # novel class c -> feature_pooled
#                     index_c = torch.where(gt_classes == c)[0].tolist()
#                     feature_pooled_c = feature_pooled[index_c]
#                     # tukey transform
#                     # feature_pooled_c = torch.pow(feature_pooled_c, 0.5)

#                     c_mean = feature_pooled_c.mean(dim=0)  # (2048, )
#                     c_std = feature_pooled_c.var(dim=0)  # (2048, )
                            
#                     # calculate the distance between novel_mean and base_mean
#                     dist_c = torch.norm(c_mean[None,:] - base_mean, p=2, dim=1)  # (60, )
#                     # _, index = dist_c.sort()
#                     dist_c = -dist_c
#                     w_lst = torch.softmax(dist_c.unsqueeze(0), dim=1)[0].to(self.device)  # (60, )
                       
#                     # selected_std = base_std[index[:1]]  # mean of top-1 base_std -> std

#                     calibrated_std = w_lst.matmul(base_std).squeeze()  # [2048]  
#                     # calibrated_std = selected_std
#                     calibrated_mean = c_mean
                            
#                     univariate_normal_dists = distributions.normal.Normal(calibrated_mean, scale=torch.sqrt(calibrated_std))
#                     # sample new features from new distribution
#                     c_rsample_features = univariate_normal_dists.rsample((self.num_sample, ))
#                     # new labels for new examples
#                     c_rsample_features = c_rsample_features.squeeze()
#                     c_rsample_classes = gt_classes.new_full((self.num_sample, ), c)

#                     new_features.append(c_rsample_features)
#                     new_classes.append(c_rsample_classes)

#                     if storage.iter >= self.warm:  
#                         sample_selected = self.sampled[c * self.num_sample: (c + 1) * self.num_sample].clone()
#                         feature_pooled_cls[index_c] = self.pro2rsample_graph(feature_pooled_cls[index_c], c_rsample_features)
#                         new_features.append(sample_selected.detach())
#                         new_classes.append(c_rsample_classes)

#                     select_num = int(0.1 * self.num_sample)
#                     # # select_num = 1
#                     indx = torch.randint(low=0, high=self.num_sample-1, size=(select_num,)).to(self.device)
#                     indx_2 = torch.randint(low=c * self.num_sample, high=(c + 1) * self.num_sample, size=(select_num,))
#                     self.sampled[indx_2] = torch.index_select(c_rsample_features, dim=0, index=indx)
                    
                
#                 if len(new_features) == 0:
#                     loss_cls_score_aug = feature_pooled_cls.new_full((1,), 0).mean()
#                 else:
#                     new_features.append(feature_pooled)
#                     new_classes.append(gt_classes)
#                     new_features, new_classes = torch.cat(new_features), torch.cat(new_classes)

#                     pred_class_logits_aug, _ = self.box_predictor(new_features, new_features)
#                     loss_cls_score_aug = F.cross_entropy(pred_class_logits_aug, new_classes, reduction='mean')
            
#         pred_class_logits, pred_proposal_deltas = self.box_predictor(feature_pooled, feature_pooled_cls)
#         # del feature_pooled            

#         outputs = FastRCNNOutputs(
#             self.box2box_transform,
#             pred_class_logits,
#             pred_proposal_deltas,
#             proposals,
#             self.smooth_l1_beta,
#         )
        
#         if self.training:
#             del features
#             losses = outputs.losses()
            
#             if base_features is not None:
#                 losses.update({"loss_cls_score_aug": loss_cls_score_aug * 0.1})  
#             return [], losses
#         else:
#             pred_instances, _ = outputs.inference(
#                 self.test_score_thresh,
#                 self.test_nms_thresh,
#                 self.test_detections_per_img,
#             )
#             return pred_instances, {}


@ROI_HEADS_REGISTRY.register()
class StandardROIHeads(ROIHeads):
    """
    It's "standard" in a sense that there is no ROI transform sharing
    or feature sharing between tasks.
    The cropped rois go to separate branches directly.
    This way, it is easier to make separate abstractions for different branches.

    This class is used by most models, such as FPN and C5.
    To implement more models, you can subclass it and implement a different
    :meth:`forward()` or a head.
    """

    def __init__(self, cfg, input_shape):
        super(StandardROIHeads, self).__init__(cfg, input_shape)
        self._init_box_head(cfg)

    def _init_box_head(self, cfg):
        # fmt: off
        pooler_resolution = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION
        pooler_scales     = tuple(1.0 / self.feature_strides[k] for k in self.in_features)
        sampling_ratio    = cfg.MODEL.ROI_BOX_HEAD.POOLER_SAMPLING_RATIO
        pooler_type       = cfg.MODEL.ROI_BOX_HEAD.POOLER_TYPE
        # fmt: on

        # If StandardROIHeads is applied on multiple feature maps (as in FPN),
        # then we share the same predictors and therefore the channel counts must be the same
        in_channels = [self.feature_channels[f] for f in self.in_features]
        # Check all channel counts are equal
        assert len(set(in_channels)) == 1, in_channels
        in_channels = in_channels[0]

        self.box_pooler = ROIPooler(
            output_size=pooler_resolution,
            scales=pooler_scales,
            sampling_ratio=sampling_ratio,
            pooler_type=pooler_type,
        )
        # Here we split "box head" and "box predictor", which is mainly due to historical reasons.
        # They are used together so the "box predictor" layers should be part of the "box head".
        # New subclasses of ROIHeads do not need "box predictor"s.
        self.box_head = build_box_head(
            cfg,
            ShapeSpec(
                channels=in_channels,
                height=pooler_resolution,
                width=pooler_resolution,
            ),
        )

        self.cls_head = build_box_head(
            cfg,
            ShapeSpec(
                channels=in_channels,
                height=pooler_resolution,
                width=pooler_resolution,
            ),
        )

        output_layer = cfg.MODEL.ROI_HEADS.OUTPUT_LAYER
        self.box_predictor = ROI_HEADS_OUTPUT_REGISTRY.get(output_layer)(
            cfg,
            self.box_head.output_size,
            self.num_classes,
            self.cls_agnostic_bbox_reg,
        )

        self.cls_predictor = ROI_HEADS_OUTPUT_REGISTRY.get(output_layer)(
            cfg,
            self.box_head.output_size,
            self.num_classes,
            self.cls_agnostic_bbox_reg,
        )

    def forward(self, images, features, proposals, targets=None):
        """
        See :class:`ROIHeads.forward`.
        """
        del images
        if self.training:
            proposals = self.label_and_sample_proposals(proposals, targets)
        del targets

        features_list = [features[f] for f in self.in_features]

        if self.training:
            losses = self._forward_box(features_list, proposals)
            return proposals, losses
        else:
            pred_instances = self._forward_box(features_list, proposals)
            return pred_instances, {}

    def _forward_box(self, features, proposals):
        """
        Forward logic of the box prediction branch.

        Args:
            features (list[Tensor]): #level input features for box prediction
            proposals (list[Instances]): the per-image object proposals with
                their matching ground truth.
                Each has fields "proposal_boxes", and "objectness_logits",
                "gt_classes", "gt_boxes".

        Returns:
            In training, a dict of losses.
            In inference, a list of `Instances`, the predicted instances.
        """
        box_features = self.box_pooler(
            features, [x.proposal_boxes for x in proposals]
        )

        cls_features = self.cls_head(box_features)
        pred_class_logits, _ = self.cls_predictor(
            cls_features
        )
        
        # if not self.training:
        #     box_features = 

        box_features = self.box_head(box_features)
        _, pred_proposal_deltas = self.box_predictor(
            box_features
        )
        del box_features

        outputs = FastRCNNOutputs(
            self.box2box_transform,
            pred_class_logits,
            pred_proposal_deltas,
            proposals,
            self.smooth_l1_beta,
        )
        if self.training:
            return outputs.losses()
        else:
            pred_instances, _ = outputs.inference(
                self.test_score_thresh,
                self.test_nms_thresh,
                self.test_detections_per_img,
            )
            return pred_instances


# @ROI_HEADS_REGISTRY.register()
# class SE(torch.nn.Module):
#     def __init__(self, nin, reduce=8):
#         super(SE, self).__init__()
#         self.gp = nn.AdaptiveAvgPool2d(1)  # Global Average Pooling
#         self.se = nn.Sequential(nn.Linear(nin, nin // reduce),
#                                 nn.ReLU(inplace=True),
#                                 nn.Linear(nin // reduce, nin),
#                                 nn.Sigmoid())
    
#     def forward(self, input):
#         x = input
#         b, c, _, _ = x.size()
#         y = self.gp(x).view(b, c)
#         y = self.se(y).view(b, c, 1, 1)
#         y = x * y.expand_as(x)
#         out = y + input
#         return out

# @ROI_HEADS_REGISTRY.register()
# class CBAMLayer(nn.Module):
#     def __init__(self, channel, reduction=16, spatial_kernel=7):
#         super(CBAMLayer, self).__init__()
#         # channel attention 压缩H,W为1
#         self.max_pool = nn.AdaptiveMaxPool2d(1)
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         # shared MLP
#         self.mlp = nn.Sequential(
#             # Conv2d比Linear方便操作
#             # nn.Linear(channel, channel // reduction, bias=False)
#             nn.Conv2d(channel, channel // reduction, 1, bias=False),
#             # inplace=True直接替换，节省内存
#             nn.ReLU(inplace=True),
#             # nn.Linear(channel // reduction, channel,bias=False)
#             nn.Conv2d(channel // reduction, channel, 1, bias=False)
#         )
#         # spatial attention
#         self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
#                               padding=spatial_kernel // 2, bias=False)
#         self.sigmoid = nn.Sigmoid()
#     def forward(self, x):
#         max_out = self.mlp(self.max_pool(x))
#         avg_out = self.mlp(self.avg_pool(x))
#         channel_out = self.sigmoid(max_out + avg_out)
#         x = channel_out * x
#         # max_out, _ = torch.max(x, dim=1, keepdim=True)
#         # avg_out = torch.mean(x, dim=1, keepdim=True)
#         # spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
#         # x = spatial_out * x
#         return x

# @ROI_HEADS_REGISTRY.register()
# class aff_with_features(nn.Module):
#     def __init__(self, channel, bias):
#         super(aff_with_features, self).__init__()
#         w = torch.FloatTensor(1, channel, 1, 1).fill_(1)
#         self.w = nn.Parameter(w, requires_grad=True)
        
#         # w2 = torch.FloatTensor(1, channel, 1, 1).fill_(1)
#         # self.w2 = nn.Parameter(w2, requires_grad=True)
        
#         # w3 = torch.FloatTensor(1, channel, 1, 1).fill_(1)
#         # self.w3 = nn.Parameter(w3, requires_grad=True)
        
#         self.bias = bias
#         if self.bias:
#             b = torch.FloatTensor(1, channel, 1, 1).fill_(0)
#             self.b = nn.Parameter(b, requires_grad=True) 
    
#     def forward(self, x):
        
#         # out1 = x1 * self.w1.expand_as(x1)
#         # out2 = x2 * self.w2.expand_as(x2)     
#         # out3 = x3 * self.w3.expand_as(x3)
#         # if self.bias:
#         #     out = out1 + out2 + out3 + self.b
#         # else:
#         #     out = out1 + out2 + out3
        
#         out = x * self.w.expand_as(x)
#         if self.bias:
#             out = out + self.b
#         else:
#             out = out      
#         return out      

# @ROI_HEADS_REGISTRY.register()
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
        
# class h_sigmoid(nn.Module):
#     def __init__(self, inplace=True):
#         super(h_sigmoid, self).__init__()
#         self.relu = nn.ReLU6(inplace=inplace)

#     def forward(self, x):
#         return self.relu(x + 3) / 6

# class h_swish(nn.Module):
#     def __init__(self, inplace=True):
#         super(h_swish, self).__init__()
#         self.sigmoid = h_sigmoid(inplace=inplace)

#     def forward(self, x):
#         return x * self.sigmoid(x)

# class coordAtt(nn.Module):
#     def __init__(self, inp, oup, reduction=32):
#         super(coordAtt, self).__init__()
#         self.pool_h = nn.AdaptiveAvgPool2d((None, 1))  # None表示与输入相同
#         self.pool_w = nn.AdaptiveAvgPool2d((1, None))

#         mip = max(8, inp // reduction)

#         self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
#         self.bn1 = nn.BatchNorm2d(mip)
#         self.act = h_swish()
        
#         self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
#         self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        

#     def forward(self, x):
#         identity = x
        
#         b,c,h,w = x.size()
#         x_h = self.pool_h(x)
#         x_w = self.pool_w(x).permute(0, 1, 3, 2)

#         y = torch.cat([x_h, x_w], dim=2)
#         y = self.conv1(y)
#         y = self.bn1(y)
#         y = self.act(y) 
        
#         x_h, x_w = torch.split(y, [h, w], dim=2)
#         x_w = x_w.permute(0, 1, 3, 2)

#         a_h = self.conv_h(x_h).sigmoid()
#         a_w = self.conv_w(x_w).sigmoid()
#         x_h = a_h.expand(-1, -1, h, w)
#         x_w = a_w.expand(-1, -1, h, w)

#         out = identity * x_w * x_h

#         return out



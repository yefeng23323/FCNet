import os
import pickle
import pdb
import cv2
import time
import torch
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import detectron2.data.detection_utils as utils
from detectron2.structures import ImageList, Boxes
from detectron2.checkpoint import DetectionCheckpointer
from defrcn.engine import DefaultTrainer
from defrcn.config import get_cfg
from sklearn.manifold import TSNE
from collections import Counter
from sklearn.cluster import DBSCAN, KMeans, SpectralClustering, AgglomerativeClustering
from sklearn_extra.cluster import KMedoids
from sklearn.mixture import GaussianMixture
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score

import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')

def generate_prototype(pkl_path, weight_path, splitID):
    # 加载参数
    cfg = get_cfg()
    cfg_path = 'configs/voc/defrcn_det_r101_base{}.yaml'.format(splitID)
    cfg.merge_from_file(cfg_path)
    
    # 加载模型
    device = torch.device(cfg.MODEL.DEVICE)
    model = DefaultTrainer.build_model(cfg)
    DetectionCheckpointer(model).load(weight_path)
    backbone = model.backbone
    roi_heads = model.roi_heads
    
    num_channels = len(cfg.MODEL.PIXEL_MEAN)
    pixel_mean = (torch.Tensor(
        cfg.MODEL.PIXEL_MEAN).to(device).view(num_channels, 1, 1))
    pixel_std = (torch.Tensor(
        cfg.MODEL.PIXEL_STD).to(device).view(num_channels, 1, 1))
    
    # 加载pkl
    # ['support_box', 'category_id', 'image_id', 'id', 'file_path']
    support_df = pd.read_pickle(pkl_path)
    feature_all, label_all = [], []
    features_dict = {}
    for cls in support_df['category_id'].unique():
        support_cls_df = support_df.loc[support_df['category_id'] == cls, :].reset_index()
        support_data_tmp = []
        support_box_tmp = []
        
        # 将同类别的img和box放在一块儿
        for index, support_img_df in support_cls_df.iterrows():
            img_path = os.path.join('./datasets', support_img_df['file_path'])
            support_data = utils.read_image(img_path, format='BGR')
            support_data = torch.as_tensor(np.ascontiguousarray(support_data.transpose(2, 0, 1)))
            support_data_tmp.append(support_data)
            
            support_box = support_img_df['support_box']
            support_box_tmp.append(Boxes([support_box]).to(device))
            label_all.append(cls)
        
        # 处理同类别的img
        support_images = [x.to(device) for x in support_data_tmp]
        support_images = [(x - pixel_mean) / pixel_std for x in support_images]
        support_images = ImageList.from_tensors(support_images, backbone.size_divisibility)
        support_features = backbone(support_images.tensor)
        
        res5_feature = roi_heads._shared_roi_transform([support_features['res4']], support_box_tmp)
        res5_feature = res5_feature.mean(dim=[2, 3])
        feature_all.append(res5_feature)
        features_dict[cls] = res5_feature
    min_len = max(2, min(Counter(label_all).values()))
    feature_all = torch.cat(feature_all, dim=0)
    assert feature_all.size(0) == len(label_all) 
    
    min_sil_score = -1
    k_best = 0
    new_label_lst = []
    new_showFeatures = None
    for k in range(2, min_len):
        showFeatures, label_lst = [], []
        for label in features_dict:
            new_feature = PrototypeCluster(k=k, prototype=features_dict[label])
            showFeatures.append(new_feature)
            label_lst += [label] * k
        showFeatures = torch.cat(showFeatures, dim=0)
        data_tsne = TSNE(n_components=2, 
                         random_state=42, 
                         learning_rate='auto', 
                         init='pca').fit_transform(showFeatures.detach().cpu().numpy())
        scores = silhouette_score(data_tsne, label_lst)
        if scores > min_sil_score:
            min_sil_score = scores
            new_showFeatures, new_label_lst, k_best = showFeatures, label_lst, k
        print(' --> n_Cluster: {}, Score: {}'.format(k, '%.6f' % scores))
        
    print('============== --> The Best n_Cluster: {} =============='.format(k_best))
    showTSNE(new_showFeatures, new_label_lst, k=k_best)
    
    prototype_file = 'KMedoids_Prototype.pkl'
    with open(prototype_file, 'wb') as handle:
        pickle.dump(new_showFeatures, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print('Saving base class prototype to ', prototype_file)

def PrototypeCluster(k=2, prototype=None):
    data_clu = prototype.detach().cpu().numpy()
    kmedoids = KMedoids(n_components=k).fit(data_clu)
    new_data = kmedoids.cluster_centers_
    return torch.from_numpy(new_data)

def labelMapper(label):
    name = ["aeroplane", "bicycle", "boat", "bottle", "car",
        "cat", "chair", "diningtable", "dog", "horse",
        "person", "pottedplant", "sheep", "train", "tvmonitor",
        "bird", "bus", "cow", "motorbike", "sofa",
    ]
    return name[label]   

def showTSNE(data, label_lst, k):
    data = data.detach().cpu().numpy()
    # data = imp.fit_transform(data)
    tsne = TSNE(n_components=2, random_state=42, learning_rate='auto', init='pca')
    data_tsne = tsne.fit_transform(data)
    scores = '%.6f' % silhouette_score(data_tsne, label_lst)
        
    unique_labels = np.unique(list(set(label_lst)))
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels))) # 使用tab20 colormap生成不同颜色
    fig = plt.figure()
        
    for i, label in enumerate(unique_labels):
        mask = label_lst == label
        plt.scatter(data_tsne[mask, 0], data_tsne[mask, 1], color=colors[i], label=labelMapper(label))
    
    plt.title("n_Cluster={}, Silhouette_Score: {}".format(k, scores))
    plt.legend(loc='best')
    plt.savefig('./tsne_FRCN_Cluster_KMedoids_Best.jpg', dpi=300)
    print("=============================== Generate Successfully! ===============================")
      
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl_path', type=str, default='', help='Path to pkl file')
    parser.add_argument('--weight_path', type=str, default='')
    parser.add_argument('--splitID', type=str, default='1')
    
    args = parser.parse_args()
    generate_prototype(pkl_path=args.pkl_path, 
                       weight_path=args.weight_path,
                       splitID=args.splitID)
        



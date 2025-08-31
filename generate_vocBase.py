import os
import pickle
import pdb
import cv2
import math
import torch
import argparse
from defrcn.config import get_cfg
from defrcn.engine import DefaultTrainer
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.structures import ImageList, Boxes
from sklearn.manifold import TSNE
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.cluster import DBSCAN, KMeans, SpectralClustering, AgglomerativeClustering
from sklearn_extra.cluster import KMedoids
from sklearn.mixture import GaussianMixture
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from defrcn.dataloader import build_detection_train_loader
import warnings
warnings.filterwarnings('ignore')


def generate_prototype_voc(weight_path, splitID):
    
    cfg = get_cfg()
    cfg_path = 'configs/voc/defrcn_det_r101_base{}.yaml'.format(splitID)
    cfg.merge_from_file(cfg_path)
    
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
    
    cfg.SOLVER.IMS_PER_BATCH = 10
    dataloader = build_detection_train_loader(cfg)
    
    features_dict = {}
    features_count = 0
    for i, input_data in enumerate(dataloader):
        # total 1500 pictures, 15*100, 100 per class
        print('Loading base features, ({} / 1500)'.format(features_count))
        if features_count == 1500:
            break
        for index in range(len(input_data)):
            inputs = input_data[index]
            img = inputs['image'].permute(1, 2, 0).detach().cpu().numpy()
            img_h, img_w = inputs['image'].shape[1], inputs['image'].shape[2]
            for j in range(len(inputs['instances'])):
                cls_j = inputs['instances'].gt_classes[j].item()
                if cls_j in features_dict.keys():
                    if len(features_dict[cls_j]) == 100:
                        continue
                bbox_j = inputs['instances'].gt_boxes[j].tensor.tolist()[0]
                bbox = [float(x) for x in bbox_j]
                bbox[0] -= 1.0
                bbox[1] -= 1.0
                crop_img, crop_box = crop_bbox(img, bbox)
                
                crop_img = torch.tensor(crop_img).to(device)
                crop_img = crop_img.permute(2, 0, 1)
                crop_img = [crop_img - pixel_mean / pixel_std]
                crop_img = ImageList.from_tensors(crop_img, backbone.size_divisibility)
                support_features = backbone(crop_img.tensor)
                
                res_feature = roi_heads._shared_roi_transform([support_features['res4']], [Boxes([crop_box]).to(device)])
                res_feature = res_feature.mean(dim=[2, 3])
                features_dict.setdefault(cls_j, []).append(res_feature.squeeze(0).detach().cpu().numpy())     
                features_count += 1
    del res_feature
    
    # new_features = 'new_feature.pkl'
    # with open(new_features, 'rb') as f:
    #     new_features = pickle.load(f)
    # new_features = new_features.detach().cpu().numpy()
    all_features, all_labels = [], []
        
    distribution_dict = {}
    
    for cls in sorted(features_dict.keys()):
        all_features.append(np.stack(features_dict[cls], axis=0))
        for _ in range(len(features_dict[cls])):
            all_labels.append(cls)
        
    # all_features.append(new_features)
    all_features = np.concatenate(all_features, axis=0)
    
    for cls in sorted(features_dict.keys()):
        tmp_dict = {}
        data_i = np.stack(features_dict[cls], axis=0)
        tmp_dict['mean'] = np.mean(data_i, axis=0)
        tmp_dict['var'] = np.var(data_i, axis=0)
        
        distribution_dict[cls] = tmp_dict

    # del features_dict
    
    # save to pkl 
    distribution_pkl = 'baseDistribution_S{}.pkl'.format(splitID)
    new_distribution_pkl_path = os.path.join('checkpoints/voc', 
                                         weight_path.split('/')[2], 
                                         'defrcn_det_r101_base{}'.format(splitID), 
                                         distribution_pkl)
    with open(new_distribution_pkl_path, 'wb') as handle:
        pickle.dump(distribution_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print('Saving base distribution to ', distribution_pkl)    
    
    all_features = np.concatenate(all_features, axis=0)
    min_len = max(2, min(Counter(all_labels).values()))
    
    min_sil_score = -1
    k_best = 0
    new_label_lst = []
    new_showFeatures = None
    for k in range(2, 16):
        showFeatures, label_lst = [], []
        for label in features_dict:
            # cluster
            new_feature = PrototypeCluster(features_dict[label], k=k)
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
    showTSNE(new_showFeatures, new_label_lst, min_sil_score)      
    
    new_features_pkl = 'cluster_Basefeatures_S{}.pkl'.format(splitID)
    new_features_pkl_path = os.path.join('checkpoints/voc', 
                                         weight_path.split('/')[2], 
                                         'defrcn_det_r101_base{}'.format(splitID), 
                                         new_features_pkl)
    with open(new_features_pkl_path, 'wb') as handle:
        pickle.dump(new_showFeatures, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print('Saving base features to ', new_features_pkl)
      

def PrototypeCluster(data, k=2):
    # data_clu = prototype.detach().cpu().numpy()
    kmedoids = KMedoids(n_clusters=k).fit(data)
    new_data = kmedoids.cluster_centers_
    
    # kmeans = KMeans(n_clusters=k).fit(data)
    # new_data = kmeans.cluster_centers_
    
    # gmm = GaussianMixture(n_components=k).fit(data)
    # new_data = gmm.means_
        
    return torch.from_numpy(np.float32(new_data))

def showTSNE(data, label_lst, scores):
    # data = data.detach().cpu().numpy()
    # data = imp.fit_transform(data)
    tsne = TSNE(n_components=2, random_state=42, learning_rate='auto', init='pca')
    data_tsne = tsne.fit_transform(data)
    # scores = '%.6f' % silhouette_score(data_tsne, label_lst)
        
    unique_labels = np.unique(list(set(label_lst)))
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels))) # 使用tab20 colormap生成不同颜色
    fig = plt.figure()
        
    for i, label in enumerate(unique_labels):
        mask = label_lst == label
        plt.scatter(data_tsne[mask, 0], data_tsne[mask, 1], color=colors[i], label=labelMapper(label))
    
    plt.title("Silhouette_Score: {}".format('%.6f' % scores))
    plt.legend(loc='best')
    plt.savefig('./tsne_kmeans_features_0715.jpg', dpi=300)
    print("=============================== Generate Successfully! ===============================")

def labelMapper(label):
    name = ["aeroplane", "bicycle", "boat", "bottle", "car",
        "cat", "chair", "diningtable", "dog", "horse",
        "person", "pottedplant", "sheep", "train", "tvmonitor",
        "bird", "bus", "cow", "motorbike", "sofa",
    ]
    return name[label]   

def crop_bbox(img, bbox):
    image_shape = img.shape[:2]  # h, w
    data_height, data_width = image_shape
    
    img = img.transpose(2, 0, 1)

    x1 = int(bbox[0])
    y1 = int(bbox[1])
    x2 = int(bbox[2])
    y2 = int(bbox[3])
    
    width = x2 - x1
    height = y2 - y1
    context_pixel = 8 #int(16 * im_scale)
    
    new_x1 = 0
    new_y1 = 0
    new_x2 = width
    new_y2 = height
    target_size = (384, 384) #(384, 384)
 
    if width >= height:
        crop_x1 = x1 - context_pixel
        crop_x2 = x2 + context_pixel
   
        # New_x1 and new_x2 will change when crop context or overflow
        new_x1 = new_x1 + context_pixel
        new_x2 = new_x1 + width
        if crop_x1 < 0:
            new_x1 = new_x1 + crop_x1
            new_x2 = new_x1 + width
            crop_x1 = 0
        if crop_x2 > data_width:
            crop_x2 = data_width
            
        short_size = height
        long_size = crop_x2 - crop_x1
        y_center = int((y2 + y1) / 2) 
        crop_y1 = int(y_center - (long_size / 2)) 
        crop_y2 = int(y_center + (long_size / 2)) 
        
        # New_y1 and new_y2 will change when crop context or overflow
        new_y1 = new_y1 + math.ceil((long_size - short_size) / 2)
        new_y2 = new_y1 + height
        if crop_y1 < 0:
            new_y1 = new_y1 + crop_y1
            new_y2 = new_y1 + height
            crop_y1 = 0
        if crop_y2 > data_height:
            crop_y2 = data_height
        
        crop_short_size = crop_y2 - crop_y1
        crop_long_size = crop_x2 - crop_x1
        square = np.zeros((3, crop_long_size, crop_long_size), dtype = np.uint8)
        delta = int((crop_long_size - crop_short_size) / 2) 
        square_y1 = delta
        square_y2 = delta + crop_short_size

        new_y1 = new_y1 + delta
        new_y2 = new_y2 + delta
        
        crop_box = img[:, crop_y1:crop_y2, crop_x1:crop_x2]
        square[:, square_y1:square_y2, :] = crop_box

    else:
        crop_y1 = y1 - context_pixel
        crop_y2 = y2 + context_pixel
   
        # New_y1 and new_y2 will change when crop context or overflow
        new_y1 = new_y1 + context_pixel
        new_y2 = new_y1 + height
        if crop_y1 < 0:
            new_y1 = new_y1 + crop_y1
            new_y2 = new_y1 + height
            crop_y1 = 0
        if crop_y2 > data_height:
            crop_y2 = data_height
            
        short_size = width
        long_size = crop_y2 - crop_y1
        x_center = int((x2 + x1) / 2) #math.ceil((x2 + x1) / 2)
        crop_x1 = int(x_center - (long_size / 2)) #int(x_center - math.ceil(long_size / 2))
        crop_x2 = int(x_center + (long_size / 2)) #int(x_center + math.floor(long_size / 2))

        # New_x1 and new_x2 will change when crop context or overflow
        new_x1 = new_x1 + math.ceil((long_size - short_size) / 2)
        new_x2 = new_x1 + width
        if crop_x1 < 0:
            new_x1 = new_x1 + crop_x1
            new_x2 = new_x1 + width
            crop_x1 = 0
        if crop_x2 > data_width:
            crop_x2 = data_width

        crop_short_size = crop_x2 - crop_x1
        crop_long_size = crop_y2 - crop_y1
        square = np.zeros((3, crop_long_size, crop_long_size), dtype = np.uint8)
        delta = int((crop_long_size - crop_short_size) / 2) 
        square_x1 = delta
        square_x2 = delta + crop_short_size

        new_x1 = new_x1 + delta
        new_x2 = new_x2 + delta
        crop_box = img[:, crop_y1:crop_y2, crop_x1:crop_x2]
        square[:, :, square_x1:square_x2] = crop_box

    square = square.astype(np.float32, copy=False)
    square_scale = float(target_size[0]) / long_size
    square = square.transpose(1,2,0)
    square = cv2.resize(square, target_size, interpolation=cv2.INTER_LINEAR) # None, None, fx=square_scale, fy=square_scale, interpolation=cv2.INTER_LINEAR)
    square = square.astype(np.uint8)

    new_x1 = int(new_x1 * square_scale)
    new_y1 = int(new_y1 * square_scale)
    new_x2 = int(new_x2 * square_scale)
    new_y2 = int(new_y2 * square_scale)

    support_data = square
    support_box = np.array([new_x1, new_y1, new_x2, new_y2]).astype(np.float32)
    return support_data, support_box    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weight_path', type=str, default='')
    parser.add_argument('--splitID', type=str, default='1')
    args = parser.parse_args()
    
    generate_prototype_voc(splitID=args.splitID, weight_path=args.weight_path)        
    
import pickle
import pdb
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import torch
import torch.nn.functional as F

f = open('voc_word2vec_word.pickle', 'rb')
data = pickle.load(f)
# keys: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]

data_lst = []
for i in data:
    data_lst.append(data[i])
data = np.stack(data_lst, axis=0)

# cos_sim matrix
similarity_matrix = np.zeros((20, 20))
for i in range(20):
    for j in range(i, 20):
        similarity = np.dot(data[i], data[j]) / (np.linalg.norm(data[i]) * np.linalg.norm(data[j]))
        similarity_matrix[i][j] = similarity
        similarity_matrix[j][i] = similarity

fig, ax = plt.subplots(figsize = (15, 15))
voc_cls = ["aeroplane", "bicycle", "boat", "bottle", "car",
        "cat", "chair", "diningtable", "dog", "horse",
        "person", "pottedplant", "sheep", "train", "tvmonitor",
        "bird", "bus", "cow", "motorbike", "sofa"]
sns.heatmap(pd.DataFrame(np.round(similarity_matrix, 2), columns = voc_cls, index = voc_cls), 
                annot=False, vmax=1, vmin = 0, xticklabels= True, yticklabels= True, square=True, cmap='Blues')
ax.set_title('VOC->word_Embedding(dim=300)', fontsize = 18)
plt.savefig('./voc-cos_sim.jpg', dpi=100)
        


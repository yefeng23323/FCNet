import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import math
# from torch_geometric.nn import GCNConv


class GraphConvolution(nn.Module):

    def __init__(self, in_dim, out_dim, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_dim
        self.out_features = out_dim
        # self.weight = nn.Parameter(torch.Tensor(in_dim, out_dim))
        # self.bias = nn.Parameter(torch.Tensor(out_dim))
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.linear2 = nn.Linear(in_dim, out_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.2)
        # self.graph_conv = nn.Conv2d(in_features, out_features, 1, padding=0, bias=False)
        # self.norm = nn.LayerNorm([out_features, 7, 7])
    
    def reset_parameters(self):
        nn.init.normal_(self.linear1.weight, std=0.01)  # nn.init.normal_(self.linear1.weight)
        nn.init.constant_(self.linear1.bias, 0)
        nn.init.normal_(self.linear2.weight, std=0.01)
        nn.init.constant_(self.linear2.bias, 0)
      
            
    def nm(self, x):
        x_mean = torch.mean(x, dim=1)
        x_std = torch.std(x, dim=1)
        x_normalized = (x - x_mean.view(-1, 1)) / x_std.view(-1, 1)
        return x_normalized

    def forward(self, input, adj): 
        input_norm = self.nm(input)
        tmp1 = self.linear1(input_norm)
        out1 = torch.mm(adj, tmp1)
        out1 = self.relu(out1)
        out1 = self.dropout(out1)
        
        tmp2 = self.linear2(out1)
        out2 = torch.mm(adj, tmp2)
        out2 = self.relu(out2)
                     
        out = input + out2
        
        # out = input + out2

        return out

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'


class GCN(torch.nn.Module):
    def __init__(self):
        super(GCN, self).__init__()

        self.feat_dim = 2048
        self.gcn_layer = GraphConvolution(self.feat_dim, self.feat_dim)

    def forward(self, input_features, adj_mat):
        # batch, channel = input_features.size(0), input_features.size(1)
        # input_features_reshape = input_features.view(batch, -1).contiguous()

        # cosine similarity
        dot_product_mat = torch.mm(input_features, torch.transpose(input_features, 0, 1))
        len_vec = torch.unsqueeze(torch.sqrt(torch.sum(input_features * input_features, dim=1)), dim=0)
        len_mat = torch.mm(torch.transpose(len_vec, 0, 1), len_vec)
        cos_sim_mat = dot_product_mat / len_mat

        adj_mat = adj_mat.to(cos_sim_mat.device)
        new_adj_mat = adj_mat * cos_sim_mat

        gcn_ft = self.gcn_layer(input_features, new_adj_mat)
        return gcn_ft
        
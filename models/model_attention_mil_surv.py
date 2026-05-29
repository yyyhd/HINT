import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb
from utils.utils import initialize_weights
import numpy as np

class Attn_Net(nn.Module):

    def __init__(self, L = 1024, D = 256, dropout = False, n_classes = 1):
        super(Attn_Net, self).__init__()
        self.module = [
            nn.Linear(L, D),
            nn.Tanh()]

        if dropout:
            # self.module.append(nn.Dropout(0.25))
            self.module.append(nn.Dropout(dropout))

        self.module.append(nn.Linear(D, n_classes))
        
        self.module = nn.Sequential(*self.module)
    
    def forward(self, x):
        return self.module(x), x # N x n_classes

class Self_Attn(nn.Module):
    """ Self attention Layer"""
    def __init__(self, in_dim):
        super(Self_Attn, self).__init__()
        self.query_conv = nn.Conv1d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.key_conv = nn.Conv1d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.ones(1))
        self.softmax = nn.Softmax(dim=-1)

        self.drop = nn.Dropout(0.01)
    def forward(self, x):
        """
            inputs :
                x : input feature maps( 1 X C X N)
            returns :
                out : self attention value + input feature
                attention:  1 X N X N  (N is number of patches)
        """
        proj_query = self.query_conv(x).permute(0, 2, 1)  # 1 X N X C
        # print(proj_query.shape)
        proj_query = self.drop(proj_query)
        proj_key = self.key_conv(x)  # 1 X C x N
        # print(proj_key.shape)
        proj_key = self.drop(proj_key)
        energy = torch.bmm(proj_query, proj_key)  # 1 X N X N
        energy = self.drop(energy)
        attention = self.softmax(energy)  # 1 X N X N

        out = torch.bmm(x, attention.permute(0, 2, 1))
        out = self.gamma * out + x

        return out, attention

class Attn_Net_Gated(nn.Module):

    def __init__(self, L=1024, D=256, dropout=False, n_classes=1):
        super(Attn_Net_Gated, self).__init__()
        self.attention_a = [
            nn.Linear(L, D),
            nn.Tanh()]

        self.attention_b = [nn.Linear(L, D),
                            nn.Sigmoid()]
        if dropout:
            # self.attention_a.append(nn.Dropout(0.25))
            self.attention_a.append(nn.Dropout(dropout))
            # self.attention_b.append(nn.Dropout(0.25))
            self.attention_b.append(nn.Dropout(dropout))

        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)
        self.attn = Self_Attn(128)
        self.attention_c = nn.Linear(D, n_classes)

    def forward(self, x):
        a = self.attention_a(x)
        b = self.attention_b(x)
        # A = a.mul(b)
        # A = self.attention_c(A)  # N x n_classes

        # self attention
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
        # print(a.shape)
        c, n = self.attn(a.permute(1, 2, 0))  # n:attention nx1x1, c:nx128x1
        c2 = c.mean(dim=-1)
        # print(c2.shape)
        d, m = self.attn(b.permute(1, 2, 0))
        d2 = d.mean(dim=-1)
        # A = a.mul(b)
        A = c2.mul(d2)
        A = A.squeeze()  # N, 128
        A = self.attention_c(A)  # N x n_classes
        # print(A.shape)
        # print(x.shape)

        return A, x


class MIL_Attention_fc(nn.Module):
    def __init__(self, gate = True, size_arg = "small", dropout = False, n_classes = 2):
        super(MIL_Attention_fc, self).__init__()
        # self.size_dict = {"small": [1024, 512, 256], "big": [1024, 512, 384]}
        self.size_dict = {"small": [2048, 256, 128], "big": [2048, 512, 384]}
        size = self.size_dict[size_arg]

        fc = [nn.Linear(size[0], size[1]), nn.ReLU()]
        if dropout:
            # fc.append(nn.Dropout(0.25))
            fc.append(nn.Dropout(dropout))

        if gate:
            attention_net = Attn_Net_Gated(L = size[1], D = size[2], dropout = dropout, n_classes = 1)

        else:
            attention_net = Attn_Net(L = size[1], D = size[2], dropout = dropout, n_classes = 1)
        
        fc.append(attention_net)
        self.attention_net = nn.Sequential(*fc)
        self.classifier = nn.Linear(size[1], n_classes)

        initialize_weights(self)
                
    def relocate(self, device_id=None):
        if device_id is not None:
            device = 'cuda:{}'.format(device_id)
            self.attention_net = self.attention_net.to(device)
            self.classifier = self.classifier.to(device)
            self.device = device
        
        else:
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.attention_net = self.attention_net.to(device)
            self.classifier = self.classifier.to(device)
            self.device = None
        
    def forward(self, h, return_features=False, attention_only=False):

        # print(h.shape)
        A, h = self.attention_net(h)
        A = torch.transpose(A, 1, 0) 
        if attention_only:
            return A
        A_raw = A 
        A = F.softmax(A, dim=1) 
        M = torch.mm(A, h) 
        logits  = self.classifier(M) 
        Y_hat = torch.topk(logits, 1, dim = 1)[1]
        Y_prob = F.softmax(logits, dim = 1)

        results_dict = {}
        if return_features:
            results_dict.update({'features': M})
        
        return logits, Y_prob, Y_hat, A_raw, results_dict

class MIL_Attention_fc_surv(MIL_Attention_fc):
    def __init__(self, gate = True, size_arg = "small", dropout = False, n_classes = 2):
        super(MIL_Attention_fc_surv, self).__init__(gate = gate, size_arg = size_arg, dropout = dropout, n_classes = n_classes)

    def forward(self, h,return_features=False, attention_only=False):
        A, h = self.attention_net(h)
        A = torch.transpose(A, 1, 0) 
        if attention_only:
            return A
        A_raw = A 
        A = F.softmax(A, dim=1)


        M = torch.mm(A, h)
        logits  = self.classifier(M) 
        Y_hat = torch.topk(logits, 1, dim = 1)[1]
        hazards = torch.sigmoid(logits)
        S = torch.cumprod(1 - hazards, dim=1)
        results_dict = {}
        if return_features:
            results_dict.update({'features': M})
        
        return hazards, S, Y_hat, A_raw, results_dict

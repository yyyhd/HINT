import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.model_attention_mil_surv import MIL_Attention_fc, MIL_Attention_fc_surv
import pdb
import os
import pandas as pd
from utils.utils import *
from utils.core_utils import EarlyStopping,  Accuracy_Logger
from utils.file_utils import save_pkl, load_pkl
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
import h5py
import math

from lifelines.utils import concordance_index
from sksurv.metrics import concordance_index_censored

def initiate_model(args, ckpt_path=None):
    print('Init Model')    
    model_dict = {"dropout": args.drop_out, 'n_classes': args.n_classes}
    
    if args.model_size is not None and args.model_type in ['attention_mil', 'attention_mil_surv']:
        model_dict.update({"size_arg": args.model_size})
    
    if args.model_type == 'attention_mil':
        model = MIL_Attention_fc(**model_dict) 

    elif args.model_type == 'attention_mil_surv': 
        model =  MIL_Attention_fc_surv(**model_dict)
    
    else:
        raise NotImplementedError

    print_network(model)

    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path)
        ckpt_clean = {}
        for key in ckpt.keys():
            ckpt_clean.update({key.replace('.module', ''):ckpt[key]})

        model.load_state_dict(ckpt_clean, strict=True)

    model.relocate()
    model.eval()
    return model

def eval(dataset, args, ckpt_path):
    model = initiate_model(args, ckpt_path)
    
    print('Init Loaders')

    loader = get_split_loader(dataset, task_type='survival')
    # patient_results, test_error, auc, aucs, df, _ = summary(model, loader, args)
    # patient_results, test_error, auc, aucs, df, _ = summary_surv(model, loader, args)

    results_dict, test_c_index, df = summary_surv(model, loader, args.n_classes)
    print('Test c-index: {:.4f}'.format(test_c_index))
    # print('test_error: ', test_error)
    # print('auc: ', auc)
    # for cls_idx in range(len(aucs)):
    #     print('class {} auc: {}'.format(cls_idx, aucs[cls_idx]))
    # return model, patient_results, test_error, auc, aucs, df
    return model, results_dict, test_c_index,df

def infer(dataset, args, ckpt_path, class_labels):
    model = initiate_model(args, ckpt_path)
    df = infer_dataset(model, dataset, args, class_labels)
    return model, df

# Code taken from pytorch/examples for evaluating topk classification on on ImageNet
def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(1.0 / batch_size))
        return res


def summary_surv(model, loader, n_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    test_loss = 0.

    all_risk_scores = np.zeros((len(loader)))
    all_censorships = np.zeros((len(loader)))
    all_event_times = np.zeros((len(loader)))
    all_hazards = np.zeros((len(loader)))
    all_survivals = np.zeros((len(loader)))

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}

    for batch_idx, (data, label, event_time, c) in enumerate(loader):
        data, label = data.to(device), label.to(device)

        slide_id = slide_ids.iloc[batch_idx]
        with torch.no_grad():
            hazards, survival, Y_hat , _, _ = model(data)

        risk = np.asscalar(-torch.sum(survival, dim=1).cpu().numpy())
        # print(hazards)
        # print(survival)
        # print(Y_hat)
        # print(risk)
        event_time = np.asscalar(event_time)
        c = np.asscalar(c)
        all_risk_scores[batch_idx] = risk
        all_censorships[batch_idx] = c
        all_event_times[batch_idx] = event_time

        patient_results.update({slide_id: {'slide_id': np.array(slide_id), 'risk': risk, 'disc_label': label.item(),
                                           'survival': event_time, 'censorship': c}})

    c_index = \
    concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]

    results_dict = {'slide_id': slide_ids, 'censorship': all_censorships, 'event_time':all_event_times,'risk': all_risk_scores}
    # for c in range(n_classes):
    #     results_dict.update({'survival_{}'.format(c): all_survivals[:, c]})
    #     results_dict.update({'hazards_{}'.format(c): all_hazards[:, c]})
    df = pd.DataFrame(results_dict)
    return patient_results, c_index, df


def summary(model, loader, args):
    acc_logger = Accuracy_Logger(n_classes=args.n_classes)
    model.eval()
    test_loss = 0.
    test_error = 0.

    all_probs = np.zeros((len(loader), args.n_classes))
    all_labels = np.zeros(len(loader))
    all_preds = np.zeros(len(loader))

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}
    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)
        slide_id = slide_ids.iloc[batch_idx]
        with torch.no_grad():
            logits, Y_prob, Y_hat, _, results_dict = model(data)
            print(logits)
            print(Y_prob)
            print(Y_hat)
            # if isinstance(model, Patch_nl_fc):
            #     Y_prob = Y_prob.mean(dim=0)
            #     Y_hat = torch.argmax(Y_prob)

        acc_logger.log(Y_hat, label)
        
        probs = Y_prob.cpu().numpy()

        all_probs[batch_idx] = probs
        all_labels[batch_idx] = label.item()
        all_preds[batch_idx] = Y_hat.item()
        
        patient_results.update({slide_id: {'slide_id': np.array(slide_id), 'prob': probs, 'label': label.item()}})
        
        error = calculate_error(Y_hat, label)
        test_error += error

    del data
    test_error /= len(loader)
    if args.n_classes > 2:
        acc1, acc3 = accuracy(torch.from_numpy(all_probs), torch.from_numpy(all_labels), topk=(1, 3))
        print('top1 acc: {:.3f}, top3 acc: {:.3f}'.format(acc1.item(), acc3.item()))
        
    if len(np.unique(all_labels)) == 1:
        auc_score = -1
    else:
        if args.n_classes == 2:
            auc_score = roc_auc_score(all_labels, all_probs[:, 1])
            aucs = []
        else:
            aucs = []
            binary_labels = label_binarize(all_labels, classes=[i for i in range(args.n_classes)])
            for class_idx in range(args.n_classes):
                if class_idx in all_labels:
                    fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
                    aucs.append(auc(fpr, tpr))
                else:
                    aucs.append(float('nan'))
            if args.micro_average:
                binary_labels = label_binarize(all_labels, classes=[i for i in range(args.n_classes)])
                fpr, tpr, _ = roc_curve(binary_labels.ravel(), all_probs.ravel())
                auc_score = auc(fpr, tpr)
            else:
                auc_score = np.nanmean(np.array(aucs))

    results_dict = {'slide_id': slide_ids, 'Y': all_labels, 'Y_hat': all_preds}
    for c in range(args.n_classes):
        results_dict.update({'p_{}'.format(c): all_probs[:,c]})
    df = pd.DataFrame(results_dict)
    return patient_results, test_error, auc_score, aucs, df, acc_logger


from __future__ import print_function

import numpy as np

import argparse
import torch
import torch.nn as nn
import pdb
import os
import pandas as pd
from utils.utils import *
from math import floor
import matplotlib.pyplot as plt
# from datasets.dataset_generic import Generic_WSI_Classification_Dataset, Generic_MIL_Dataset, save_splits
import h5py
from utils.core_utils_surv import train_fl_surv, train_surv
from datasets.dataset_survival import Generic_WSI_Survival_Dataset, Generic_MIL_Survival_Dataset

from utils.eval_utils import *
os.environ['CUDA_VISIBLE_DEVICES'] = '3'

# Training settings
parser = argparse.ArgumentParser(description='CLAM Evaluation Script')
parser.add_argument('--data_root_dir', type=str, default='./features_directory',
                    help='data directory')
parser.add_argument('--results_dir', type=str, default='./results',
                    help='relative path to results folder, i.e. '+
                    'the directory containing models_exp_code relative to project root (default: ./results)')
parser.add_argument('--save_exp_code', type=str, default='None_s89',
                    help='experiment code to save eval results')
parser.add_argument('--models_exp_code', type=str, default='None_s89',
                    help='experiment code to load trained models (directory under results_dir containing model checkpoints')
parser.add_argument('--splits_dir', type=str, default=None,
                    help='splits directory, if using custom splits other than what matches the task (default: None)')
parser.add_argument('--model_size', type=str, choices=['small', 'big'], default='small',
                    help='size of model (default: small)')
parser.add_argument('--model_type', type=str, choices=['clam_sb', 'clam_mb', 'mil'], default='attention_mil_surv',
                    help='type of model (default: clam_sb)')
parser.add_argument('--drop_out', action='store_true', default=0.1,
                    help='whether model uses dropout')
parser.add_argument('--k', type=int, default=10, help='number of folds (default: 10)')
parser.add_argument('--k_start', type=int, default=-1, help='start fold (default: -1, last fold)')
parser.add_argument('--k_end', type=int, default=-1, help='end fold (default: -1, first fold)')
parser.add_argument('--fold', type=int, default=-1, help='single fold to evaluate')
parser.add_argument('--micro_average', action='store_true', default=False, 
                    help='use micro_average instead of macro_avearge for multiclass AUC')
parser.add_argument('--split', type=str, choices=['train', 'val', 'test', 'all'], default='test')
parser.add_argument('--task', type=str, default='survival_100', choices=['task_1_tumor_vs_normal',  'task_2_tumor_subtyping'])
parser.add_argument('--inst_name', type=str, default=None)
parser.add_argument('--no_fl', action='store_true', default=True, help='train on centralized data')
parser.add_argument('--n_classes', type=int, default=4, help='n_classes') #bin

args = parser.parse_args()

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

args.save_dir = os.path.join('./eval_results', 'EVAL_' + str(args.save_exp_code))
args.models_dir = os.path.join(args.results_dir, str(args.models_exp_code))

os.makedirs(args.save_dir, exist_ok=True)

if args.splits_dir is None:
    args.splits_dir = args.models_dir

assert os.path.isdir(args.models_dir)
assert os.path.isdir(args.splits_dir)

settings = {'task': args.task,
            'split': args.split,
            'save_dir': args.save_dir, 
            'models_dir': args.models_dir,
            'model_type': args.model_type,
            'drop_out': args.drop_out,
            'model_size': args.model_size}

with open(args.save_dir + '/eval_experiment_{}.txt'.format(args.save_exp_code), 'w') as f:
    print(settings, file=f)
f.close()

print(settings)



if args.task == 'task_1':
    args.n_classes=2
    dataset = Generic_MIL_Dataset(csv_path = '',
                            data_dir= os.path.join(args.data_root_dir, 'features_directory'),
                            shuffle = False, 
                            print_info = True,
                            label_dict = {0:0, 1:1},
                            patient_strat=False,
                            ignore=[])

elif args.task == 'survival_100':
   dataset = Generic_MIL_Survival_Dataset(csv_path = 'dataset_csv/test.csv',
										   data_dir= os.path.join(args.data_root_dir, 'features_directory_danxibao'),
										   shuffle = False,
										   print_info=True,
										   label_col = 'survival_months',
										   inst = args.inst_name,
										   ignore=[])




else:
    raise NotImplementedError

if args.k_start == -1:
    start = 0
else:
    start = args.k_start
if args.k_end == -1:
    end = args.k
else:
    end = args.k_end

if args.fold == -1:
    folds = range(start, end)
else:
    folds = range(args.fold, args.fold+1)
ckpt_paths = [os.path.join(args.models_dir, 's_{}_checkpoint.pt'.format(fold)) for fold in folds]
datasets_id = {'train': 0, 'val': 1, 'test': 2, 'all': -1}

if __name__ == "__main__":
    all_results = []
    all_auc = []
    all_acc = []
    all_val_c_index = []
    all_test_c_index = []
    for ckpt_idx in range(len(ckpt_paths)):
        if datasets_id[args.split] < 0:
            split_dataset = dataset
        else:
            
            csv_path = '{}/test.csv'.format(args.splits_dir, folds[ckpt_idx])
            datasets = dataset.return_splits(from_id=False, csv_path=csv_path, no_fl=args.no_fl)
            split_dataset = datasets[datasets_id[args.split]]
        model,  results_dict, test_c_index, df  = eval(split_dataset, args, ckpt_paths[ckpt_idx])
        all_test_c_index.append(test_c_index)
     
        df.to_csv(os.path.join(args.save_dir, 'fold_{}.csv'.format(folds[ckpt_idx])), index=False)

    # final_df = pd.DataFrame({'folds': folds, 'test_c_index': all_test_c_index})
    final_df = pd.DataFrame({'test_c_index': all_test_c_index})


    if len(folds) != args.k:
        save_name = 'summary_partial_{}_{}.csv'.format(start, end)
    else:
        save_name = 'summary.csv'
    final_df.to_csv(os.path.join(args.save_dir, save_name))



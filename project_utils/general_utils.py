import os
import random
import argparse
from datetime import datetime

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def seed_torch(seed=1029):

    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def get_mean_lr(optimizer):
    return torch.mean(torch.Tensor([param_group['lr'] for param_group in optimizer.param_groups])).item()


def init_experiment(args, exp_name):
    """
    Create `{args.exp_root}/{exp_name}/{timestamp}/` holding the tensorboard logs and a
    `checkpoints/` folder. Sets `args.log_dir`, `args.model_dir`, `args.model_path` and `args.writer`.
    """
    args.cuda = torch.cuda.is_available()

    root_dir = os.path.join(args.exp_root, exp_name)
    log_dir = os.path.join(root_dir, datetime.now().strftime('%Y%m%d-%H%M%S'))
    while os.path.exists(log_dir):
        log_dir = os.path.join(root_dir, datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    os.makedirs(log_dir)
    args.log_dir = log_dir

    args.model_dir = os.path.join(args.log_dir, 'checkpoints')
    os.makedirs(args.model_dir)
    args.model_path = os.path.join(args.model_dir, 'model.pt')

    print(f'Experiment saved to: {args.log_dir}')

    args.writer = SummaryWriter(log_dir=args.log_dir)

    hparam_dict = {}
    for k, v in vars(args).items():
        if isinstance(v, (int, float, str, bool, torch.Tensor)):
            hparam_dict[k] = v
    args.writer.add_hparams(hparam_dict=hparam_dict, metric_dict={})

    print(args)

    return args

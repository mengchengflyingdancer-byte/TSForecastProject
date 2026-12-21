import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau

def get_optimizer(model, args):
    """获取优化器 Adam/AdamW/SGD/RMSprop"""
    params = model.parameters()
    if args.optimizer == "adam":
        return optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == "adamw":
        return optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == "sgd":
        return optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    elif args.optimizer == "rmsprop":
        return optim.RMSprop(params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"不支持优化器 {args.optimizer}")

def get_scheduler(optimizer, args):
    """获取学习率调度器"""
    if args.lr_scheduler == "none":
        return None
    elif args.lr_scheduler == "cosine":
        return CosineAnnealingLR(optimizer, T_max=args.t_max, eta_min=1e-6)
    elif args.lr_scheduler == "step":
        return StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    elif args.lr_scheduler == "plateau":
        return ReduceLROnPlateau(optimizer, mode="min", patience=args.patience_lr, factor=args.gamma)
    else:
        raise ValueError(f"不支持调度器 {args.lr_scheduler}")
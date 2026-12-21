import torch
import torch.nn as nn
import torch.nn.functional as F

def get_loss_function(loss_type: str, task_name: str):
    """
    多任务损失函数生成器
    :param loss_type: mse/mae/cross_entropy/bce
    :param task_name: 预测/填充/异常/分类
    """
    if task_name in ["long_term_forecast", "short_term_forecast", "imputation", "anomaly_detection"]:
        # 时序回归任务
        if loss_type == "mse":
            return nn.MSELoss()
        elif loss_type == "mae":
            return nn.L1Loss()
        else:
            raise ValueError(f"回归任务不支持 {loss_type}，仅mse/mae")
    elif task_name == "classification":
        # 分类任务
        if loss_type == "cross_entropy":
            return nn.CrossEntropyLoss()
        elif loss_type == "bce":
            return nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"分类任务仅支持 cross_entropy / bce")
    else:
        raise NotImplementedError(f"未实现任务 {task_name}")

def anomaly_score(pred, label):
    """异常检测打分：逐样本MSE误差"""
    return torch.mean((pred - label) ** 2, dim=-1)

class DualDepositLoss(nn.Module):
    def __init__(self, alpha=0.7):
        super().__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()
    def forward(self, pred_delta, true_delta, pred_end, true_end):
        loss_delta = self.mse(pred_delta, true_delta)
        loss_end = self.mse(pred_end, true_end)
        total_loss = self.alpha * loss_delta + (1 - self.alpha) * loss_end
        return total_loss, loss_delta, loss_end
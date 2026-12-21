import torch
import torch.nn as nn

class BaseTimeSeriesModel(nn.Module):
    """所有时序模型统一基类，强制标准化forward入参"""
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.c_out = configs.c_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        """
        统一前向接口，所有模型必须实现
        :param x_enc: [B, seq_len, enc_in] 输入序列
        :param x_mark_enc: 时间特征，None/[B, seq_len, feat_dim]
        :param x_dec: [B, seq_len+pred_len, enc_in] decoder输入
        :param x_mark_dec: decoder时间特征
        :param mask: 缺失掩码，填充任务使用
        :return: 预测输出
            预测/填充/异常：[B, pred_len, c_out]
            分类：[B, num_class]
        """
        raise NotImplementedError("子类必须实现forward方法")

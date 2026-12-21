import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
from layers.Embed import DataEmbedding
from layers.Conv_Blocks import Inception_Block_V1
from models.base_model import BaseTimeSeriesModel


def FFT_for_Period(x, k):
    B, T, C = x.shape
    xf = torch.fft.rfft(x, dim=1)
    amp = torch.abs(xf)
    # 沿时间维度取平均振幅
    amp_mean = torch.mean(amp, dim=[0, 2])
    # 取topk频率下标，纯torch，不用numpy
    top_vals, top_idx = torch.topk(amp_mean, k)
    # 计算周期 T / freq_idx
    period_list = []
    for idx in top_idx:
        if idx == 0:
            period = T
        else:
            period = T / idx.float()
        period_list.append(period)
    period_list = torch.stack(period_list)
    # 权重用振幅归一化
    period_weight = torch.softmax(top_vals, dim=0)
    return period_list, period_weight




class TimesBlock(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.d_model = configs.d_model
        self.top_k = configs.top_k
        self.num_kernels = configs.num_kernels
        self.inception = Inception_Block_V1(self.d_model, self.d_model, self.num_kernels)
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, x):
        B, T, C = x.shape
        xf = torch.fft.rfft(x, dim=1)
        amp = torch.abs(xf)
        amp_mean = torch.mean(amp, dim=[0, 2])
        top_vals, top_idx = torch.topk(amp_mean, self.top_k)

        mask = torch.zeros_like(xf)
        mask[:, :, top_idx] = 1
        xf_filter = xf * mask
        x_freq = torch.fft.irfft(xf_filter, n=T, dim=1)

        period_list, period_weight = FFT_for_Period(x, self.top_k)
        res = []
        for i in range(self.top_k):
            period = period_list[i]
            p_int = int(period.item())
            div_int = int((T // period).item())
            out = x_freq.reshape(B, div_int, p_int, C)
            out = torch.mean(out, dim=2)
            out = self.inception(out)
            out = out.repeat(1, p_int, 1)
            res.append(out)
        x = x + torch.stack(res, dim=-1).sum(-1)
        return self.norm(x)



# class TimesBlock(nn.Module):
#     def __init__(self, configs):
#         super(TimesBlock, self).__init__()
#         self.seq_len = configs.seq_len
#         self.pred_len = configs.pred_len
#         self.k = configs.top_k
#         # parameter-efficient design
#         self.conv = nn.Sequential(
#             Inception_Block_V1(configs.d_model, configs.d_ff,
#                                num_kernels=configs.num_kernels),
#             nn.GELU(),
#             Inception_Block_V1(configs.d_ff, configs.d_model,
#                                num_kernels=configs.num_kernels)
#         )

    # def forward(self, x):
    #     B, T, N = x.size()
    #     period_list, period_weight = FFT_for_Period(x, self.k)
    #
    #     res = []
    #     for i in range(self.k):
    #         period = period_list[i]
    #         # padding
    #         if (self.seq_len + self.pred_len) % period != 0:
    #             length = (
    #                              ((self.seq_len + self.pred_len) // period) + 1) * period
    #             # padding = torch.zeros([x.shape[0], (length - (self.seq_len + self.pred_len)), x.shape[2]]).to(x.device)
    #             b_dim = int(x.shape[0])
    #             c_dim = int(x.shape[2])
    #             pad_len = int(length - (self.seq_len + self.pred_len))
    #             padding = torch.zeros((b_dim, pad_len, c_dim), device=x.device)
    #
    #             out = torch.cat([x, padding], dim=1)
    #         else:
    #             length = (self.seq_len + self.pred_len)
    #             out = x
    #         # reshape
    #         out = out.reshape(B, length // period, period,
    #                           N).permute(0, 3, 1, 2).contiguous()
    #         # 2D conv: from 1d Variation to 2d Variation
    #         out = self.conv(out)
    #         # reshape back
    #         out = out.permute(0, 2, 3, 1).reshape(B, -1, N)
    #         res.append(out[:, :(self.seq_len + self.pred_len), :])
    #     res = torch.stack(res, dim=-1)
    #     # adaptive aggregation
    #     period_weight = F.softmax(period_weight, dim=1)
    #     period_weight = period_weight.unsqueeze(
    #         1).unsqueeze(1).repeat(1, T, N, 1)
    #     res = torch.sum(res * period_weight, -1)
    #     # residual connection
    #     res = res + x
    #     return res


class TimesNet(BaseTimeSeriesModel):
    def __init__(self, configs):
        super(TimesNet, self).__init__(configs)
        self.configs = configs
        self.task_name = configs.task_name
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.e_layers = configs.e_layers
        self.d_model = configs.d_model
        self.top_k = configs.top_k
        self.num_kernels = configs.num_kernels
        self.embed = configs.embed
        self.freq = configs.freq
        self.time_feat_dim = configs.time_feat_dim

        self.model = nn.ModuleList([TimesBlock(configs) for _ in range(self.e_layers)])
        self.enc_embedding = DataEmbedding(configs.enc_in, self.d_model, self.embed, self.freq, configs.dropout, self.time_feat_dim)
        self.layer_norm = nn.LayerNorm(self.d_model)

        if self.task_name == "long_term_forecast":
            self.predict_linear = nn.Linear(self.seq_len, self.seq_len + self.pred_len)
            # 双输出头 适配 DualDepositLoss
            self.head_delta = nn.Linear(self.d_model, 1)
            self.head_end = nn.Linear(self.d_model, 1)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # 原始局部标准化逻辑不变
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out = self.predict_linear(enc_out.permute(0, 2, 1)).permute(0, 2, 1)
        for block in self.model:
            enc_out = block(enc_out)
        enc_out = self.layer_norm(enc_out)

        pred_delta = self.head_delta(enc_out)[:, -self.pred_len:, :]
        pred_end = self.head_end(enc_out)[:, -self.pred_len:, :]
        return pred_delta, pred_end, means, stdev

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == "long_term_forecast":
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return None

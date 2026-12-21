import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

def process_single_df(sub_df, target_col_name, embed_mode):
    """单张子df预处理：生成特征矩阵、基础sin/cos时间矩阵、目标列下标"""
    raw_target_idx = sub_df.columns.get_loc(target_col_name)
    feat_cols = []
    xm_base = None

    if embed_mode == "sin_cos":
        # 生成周期特征
        sub_df["month"] = sub_df["date"].dt.month
        sub_df["weekday"] = sub_df["date"].dt.weekday
        sub_df["day"] = sub_df["date"].dt.day
        sub_df["quarter"] = sub_df["date"].dt.quarter
        sub_df["is_month_end"] = ((sub_df["date"] + pd.Timedelta(days=1)).dt.month != sub_df["date"].dt.month).astype(float)

        sub_df["month_sin"] = np.sin(2 * np.pi * (sub_df["month"] - 1) / 12)
        sub_df["month_cos"] = np.cos(2 * np.pi * (sub_df["month"] - 1) / 12)
        sub_df["qtr_sin"] = np.sin(2 * np.pi * (sub_df["quarter"] - 1) / 4)
        sub_df["qtr_cos"] = np.cos(2 * np.pi * (sub_df["quarter"] - 1) / 4)
        sub_df["wd_sin"] = np.sin(2 * np.pi * sub_df["weekday"] / 7)
        sub_df["wd_cos"] = np.cos(2 * np.pi * sub_df["weekday"] / 7)
        sub_df["day_sin"] = np.sin(2 * np.pi * (sub_df["day"] - 1) / 31)
        sub_df["day_cos"] = np.cos(2 * np.pi * (sub_df["day"] - 1) / 31)

        base_time_cols = ["month_sin","month_cos","qtr_sin","qtr_cos","wd_sin","wd_cos","day_sin","day_cos","is_month_end"]
        drop_cols = ["date","month","weekday","day","quarter","is_month_end"] + base_time_cols
        feat_cols = [c for c in sub_df.columns if c not in drop_cols]
        data_mat = sub_df[feat_cols].values
        xm_base = sub_df[base_time_cols].values
    else:
        feat_cols = [c for c in sub_df.columns if c != "date"]
        data_mat = sub_df[feat_cols].values

    # 修正目标列下标，解决列索引越界
    feat_name_list = feat_cols
    target_new_idx = feat_name_list.index(target_col_name)
    return data_mat, xm_base, target_new_idx


def build_samples(sub_df, norm_mat, xm_base, seq_len, target_idx, embed_mode):
    sample_list = []
    # 关键：复制一份重置索引的子表，下标0开始连续
    sub_df_reset = sub_df.reset_index(drop=True)
    for year in sub_df_reset["date"].dt.year.unique():
        year_slice = sub_df_reset[sub_df_reset["date"].dt.year == year]
        for m in range(1, 13):
            month_slice = year_slice[year_slice["date"].dt.month == m].reset_index(drop=True)
            if len(month_slice) == 0:
                continue
            end_cond = month_slice["is_month_end"] == True
            if not end_cond.any():
                continue
            end_local = month_slice[end_cond].index[0]
            end_date = month_slice.iloc[end_local]["date"]

            # ========== 修复：取子集内部连续行下标 ==========
            end_mask = sub_df_reset["date"] == end_date
            end_sub_idx = sub_df_reset[end_mask].index[0]
            label_end = norm_mat[end_sub_idx, target_idx]

            for base_day in range(1, 21):
                for offset in [-2, -1, 0, 1, 2]:
                    curr_day = base_day + offset
                    if not (1 <= curr_day <= 20):
                        continue
                    day_cond = month_slice["day"] == curr_day
                    if not day_cond.any():
                        continue
                    day_local = month_slice[day_cond].index[0]
                    day_date = month_slice.iloc[day_local]["date"]

                    # ========== 修复：取子集内部连续行下标 ==========
                    day_mask = sub_df_reset["date"] == day_date
                    day_sub_idx = sub_df_reset[day_mask].index[0]

                    start = day_sub_idx - seq_len + 1
                    if start < 0:
                        continue
                    x_seq = norm_mat[start: day_sub_idx + 1]
                    xm_seq = xm_base[start: day_sub_idx + 1] if xm_base is not None else None
                    curr_balance = x_seq[-1, target_idx]
                    label_delta = label_end - curr_balance

                    full_xm = None
                    if embed_mode == "sin_cos":
                        remain = end_local - day_local
                        r_sin = np.sin(2 * np.pi * remain / 31)
                        r_cos = np.cos(2 * np.pi * remain / 31)
                        extra = np.full((xm_seq.shape[0], 2), [r_sin, r_cos])
                        full_xm = np.concatenate([xm_seq, extra], axis=-1)
                    sample_list.append((x_seq, full_xm, label_delta, label_end))
    return sample_list

class MonthEndDataset(Dataset):
    def __init__(self, samples, seq_len, pred_len):
        self.samples = samples
        self.seq_len = seq_len
        self.pred_len = pred_len
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        x_enc, x_mark, delta_y, end_y = self.samples[idx]
        dummy_dec = np.zeros((self.seq_len + self.pred_len, x_enc.shape[-1]))
        dummy_dec_mark = np.zeros_like(x_mark) if x_mark is not None else None
        return (
            torch.FloatTensor(x_enc),
            torch.FloatTensor(dummy_dec),
            torch.FloatTensor(x_mark) if x_mark is not None else None,
            torch.FloatTensor(dummy_dec_mark) if dummy_dec_mark is not None else None,
            torch.FloatTensor([delta_y]),
            torch.FloatTensor([end_y])
        )

def load_csv_data(args):
    df = pd.read_csv(args.data_path)
    df["date"] = pd.to_datetime(df["date"])
    target_name = args.target_col

    # 1. 按日期切分三份独立子表
    if args.split_mode == "custom":
        train_end = pd.to_datetime(args.train_end_date)
        val_end = pd.to_datetime(args.val_end_date)
        train_df = df[df["date"] <= train_end].copy()
        val_df = df[(df["date"] > train_end) & (df["date"] <= val_end)].copy()
        test_df = df[df["date"] > val_end].copy()
    else:
        total_n = len(df)
        tr_n = int(total_n * args.train_ratio)
        va_n = tr_n + int(total_n * args.val_ratio)
        train_df = df.iloc[:tr_n].copy()
        val_df = df.iloc[tr_n:va_n].copy()
        test_df = df.iloc[va_n:].copy()

    # 2. 分别处理三份表，得到原始矩阵、时间矩阵、目标列下标
    train_raw, train_xm, target_idx = process_single_df(train_df, target_name, args.embed)
    val_raw, val_xm, _ = process_single_df(val_df, target_name, args.embed)
    test_raw, test_xm, _ = process_single_df(test_df, target_name, args.embed)

    # 3. 仅训练集统计量标准化，完全匹配你的思路
    train_mean = np.mean(train_raw, axis=0, keepdims=True)
    train_std = np.std(train_raw, axis=0, keepdims=True) + 1e-5
    train_norm = (train_raw - train_mean) / train_std
    val_norm = (val_raw - train_mean) / train_std
    test_norm = (test_raw - train_mean) / train_std

    # 行数严格对齐，一一对应
    assert len(train_norm) == len(train_df)
    assert len(val_norm) == len(val_df)
    assert len(test_norm) == len(test_df)

    # 4. 滑窗生成样本
    train_samples = build_samples(train_df.reset_index(drop=True), train_norm, train_xm, args.seq_len, target_idx,
                                  args.embed)
    val_samples = build_samples(val_df.reset_index(drop=True), val_norm, val_xm, args.seq_len, target_idx, args.embed)
    test_samples = build_samples(test_df.reset_index(drop=True), test_norm, test_xm, args.seq_len, target_idx,
                                 args.embed)

    # 5. 训练集复合权重：月份 + 预测日期（20号权重最高）
    weights = []
    for _, x_mark, _, _ in train_samples:
        if x_mark is None:
            weights.append(1.0)
            continue
        # 月份权重
        ms, mc = x_mark[-1][0], x_mark[-1][1]
        rad = np.arctan2(ms, mc)
        month = int(np.round((rad / (2*np.pi)) * 12) + 1)
        if month == 12:
            w_m = 1.5
        elif month in [3,6,9]:
            w_m = 1.3
        else:
            w_m = 1.0
        # 日期权重 1~20，20号1.5
        ds, dc = x_mark[-1][6], x_mark[-1][7]
        day_rad = np.arctan2(ds, dc)
        day = int(np.round((day_rad / (2*np.pi)) * 31) + 1)
        day = np.clip(day, 1, 20)
        w_d = 1.0 + (day - 1) / 19 * 0.5
        weights.append(w_m * w_d)

    # 数据集与加载器
    train_ds = MonthEndDataset(train_samples, args.seq_len, args.pred_len)
    val_ds = MonthEndDataset(val_samples, args.seq_len, args.pred_len)
    test_ds = MonthEndDataset(test_samples, args.seq_len, args.pred_len)

    sampler = WeightedRandomSampler(weights, len(train_samples), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    return train_loader, val_loader, test_loader, train_mean, train_std

# class TimeSeriesDataset(Dataset):
#     def __init__(self, data, seq_len, label_len, pred_len):
#         self.data = data
#         self.seq_len = seq_len
#         self.label_len = label_len
#         self.pred_len = pred_len
#         self.total_len = seq_len + pred_len
#
#     def __len__(self):
#         return len(self.data) - self.total_len + 1
#
#     def __getitem__(self, idx):
#         # x_enc: 历史输入 [seq_len, n_feat]
#         x_enc = self.data[idx:idx+self.seq_len]
#         # x_dec: decoder输入，前label_len真实，后pred_len占位0
#         x_dec = self.data[idx+self.seq_len-self.label_len : idx+self.seq_len+self.pred_len]
#         return torch.FloatTensor(x_enc), torch.FloatTensor(x_dec)
#
# import pandas as pd
# import numpy as np
# import torch
# from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
#
# def load_csv_data(args):
#     df = pd.read_csv(args.data_path)
#     df["date"] = pd.to_datetime(df["date"])
#     x_mark_base = None
#     data_raw = None
#
#     # 1. 根据列名获取目标列索引
#     if args.target_col not in df.columns:
#         raise ValueError(f"目标列 {args.target_col} 不存在，数据集列：{list(df.columns)}")
#     target_idx = df.columns.get_loc(args.target_col)
#
#     # 2. sin_cos模式生成手工正余弦时间特征
#     if args.embed == "sin_cos":
#         df["year"] = df["date"].dt.year
#         df["month"] = df["date"].dt.month
#         df["weekday"] = df["date"].dt.weekday
#         df["day"] = df["date"].dt.day
#         df["quarter"] = df["date"].dt.quarter
#         df["is_month_end"] = ((df["date"] + pd.Timedelta(days=1)).dt.month != df["date"].dt.month).astype(float)
#
#         # 周期编码
#         df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
#         df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)
#         df["qtr_sin"] = np.sin(2 * np.pi * (df["quarter"] - 1) / 4)
#         df["qtr_cos"] = np.cos(2 * np.pi * (df["quarter"] - 1) / 4)
#         df["wd_sin"] = np.sin(2 * np.pi * df["weekday"] / 7)
#         df["wd_cos"] = np.cos(2 * np.pi * df["weekday"] / 7)
#         df["day_sin"] = np.sin(2 * np.pi * (df["day"] - 1) / 31)
#         df["day_cos"] = np.cos(2 * np.pi * (df["day"] - 1) / 31)
#
#         base_time_cols = ["month_sin","month_cos","qtr_sin","qtr_cos","wd_sin","wd_cos","day_sin","day_cos","is_month_end"]
#         drop_cols = ["date","year","month","weekday","day","quarter","is_month_end"] + base_time_cols
#         feat_cols = [c for c in df.columns if c not in drop_cols]
#         data_raw = df[feat_cols].values
#         x_mark_base = df[base_time_cols].values
#     else:
#         # fixed/timeF 不生成手工特征，交给TimesNet原生逻辑
#         feat_cols = [c for c in df.columns if c != "date"]
#         data_raw = df[feat_cols].values
#
#     # 单/多变量
#     if args.features == "S":
#         data_raw = data_raw[:, target_idx:target_idx+1]
#         args.enc_in = 1
#         args.c_out = 1
#     elif args.features == "MS":
#         args.enc_in = data_raw.shape[-1]
#         args.c_out = 1
#     else:
#         args.enc_in = data_raw.shape[-1]
#         args.c_out = data_raw.shape[-1]
#
#     # 3. 时序切分：自定义日期 / 比例切分
#     n = len(data_raw)
#     if args.split_mode == "custom":
#         train_end_dt = pd.to_datetime(args.train_end_date)
#         val_end_dt = pd.to_datetime(args.val_end_date)
#         train_mask = df["date"] <= train_end_dt
#         val_mask = (df["date"] > train_end_dt) & (df["date"] <= val_end_dt)
#         train_end = df[train_mask].index[-1] + 1
#         val_end = df[val_mask].index[-1] + 1
#         # if not (0 < train_end < val_end < n):
#         #     raise ValueError("自定义拆分日期顺序非法")
#     else:
#         train_end = int(n * args.train_ratio)
#         val_end = train_end + int(n * args.val_ratio)
#
#     # 切分数据与时间特征
#     train_data = data_raw[:train_end]
#     val_data = data_raw[train_end:val_end]
#     test_data = data_raw[train_end:val_end]
#     # test_data = data_raw[val_end:]
#     train_xm = x_mark_base[:train_end] if x_mark_base is not None else None
#     val_xm = x_mark_base[train_end:val_end] if x_mark_base is not None else None
#     test_xm = x_mark_base[train_end:val_end] if x_mark_base is not None else None
#
#     # 标准化（仅训练集统计量）
#     train_mean = np.mean(train_data, axis=0, keepdims=True)
#     train_std = np.std(train_data, axis=0, keepdims=True) + 1e-5
#     train_norm = (train_data - train_mean) / train_std
#     val_norm = (val_data - train_mean) / train_std
#     test_norm = (test_data - train_mean) / train_std
#
#     # ===================== 定制样本生成函数（1~20日锚点±2平移） =====================
#     def generate_custom_samples(norm_data, xm_base, sub_df, seq_len):
#         samples = []
#         for year in sub_df["date"].dt.year.unique():
#             for month in range(1, 13):
#                 month_df = sub_df[(sub_df.year == year) & (sub_df.month == month)].reset_index(drop=True)
#                 if len(month_df) == 0:
#                     continue
#                 end_filter = month_df["is_month_end"] == True
#                 if not end_filter.any():
#                     continue
#                 end_local_idx = month_df[end_filter].index[0]
#                 print('end_local_idx', end_local_idx)
#
#                 # ========== 修复点1：不用全局name，从sub_df匹配月末行在分段norm_data里的下标 ==========
#                 end_row = month_df.iloc[end_local_idx]
#                 # 该行在当前分段sub_df里的下标
#                 sub_end_idx = end_row.name
#                 # 直接取分段归一化数组的月末值
#                 end_target_val = norm_data[sub_end_idx, target_idx]
#
#                 # 剩余天数（仅当月局部下标，不受全局影响）
#                 remain_days = end_local_idx - target_local_idx
#
#                 # 下面循环1~20日锚点逻辑不变
#                 for base_day in range(1, 21):
#                     for offset in [-2, -1, 0, 1, 2]:
#                         curr_day = base_day + offset
#                         if curr_day < 1 or curr_day > 20:
#                             continue
#                         day_filter = month_df["day"] == curr_day
#                         if not day_filter.any():
#                             continue
#                         target_local_idx = month_df[day_filter].index[0]
#                         target_row = month_df.iloc[target_local_idx]
#                         target_sub_idx = target_row.name
#                         start_idx = target_sub_idx - seq_len + 1
#                         if start_idx < 0:
#                             continue
#
#                         x_enc_slice = norm_data[start_idx: target_sub_idx + 1]
#                         xm_slice = xm_base[start_idx: target_sub_idx + 1] if xm_base is not None else None
#                         current_deposit = x_enc_slice[-1, target_idx]
#                         delta_gap = end_target_val - current_deposit
#
#                         if args.embed == "sin_cos":
#                             r_sin = np.sin(2 * np.pi * remain_days / 31)
#                             r_cos = np.cos(2 * np.pi * remain_days / 31)
#                             extra = np.full((xm_slice.shape[0], 2), [r_sin, r_cos])
#                             full_xmark = np.concatenate([xm_slice, extra], axis=-1)
#                         else:
#                             full_xmark = None
#                         samples.append((x_enc_slice, full_xmark, delta_gap, end_target_val))
#         return samples
#     # print('df={}'.format(df.head()))
#     train_samples = generate_custom_samples(train_norm, train_xm, df.iloc[:train_end].reset_index(drop=True), args.seq_len)
#     val_samples = generate_custom_samples(val_norm, val_xm, df.iloc[train_end:val_end].reset_index(drop=True), args.seq_len)
#     test_samples = generate_custom_samples(test_norm, test_xm,  df.iloc[train_end:val_end].reset_index(drop=True), args.seq_len)
#
#     # 数据集类，输出兼容原有训练循环输入
#     class MonthEndDataset(Dataset):
#         def __init__(self, sample_list, seq_len, pred_len):
#             self.samples = sample_list
#             self.seq_len = seq_len
#             self.pred_len = pred_len
#         def __len__(self):
#             return len(self.samples)
#         def __getitem__(self, idx):
#             x_enc, x_mark_enc, delta_label, end_label = self.samples[idx]
#             dummy_dec = np.zeros((self.seq_len + self.pred_len, x_enc.shape[-1]))
#             dummy_dec_mark = np.zeros_like(x_mark_enc) if x_mark_enc is not None else None
#             return (
#                 torch.FloatTensor(x_enc),
#                 torch.FloatTensor(dummy_dec),
#                 torch.FloatTensor(x_mark_enc) if x_mark_enc is not None else None,
#                 torch.FloatTensor(dummy_dec_mark) if dummy_dec_mark is not None else None,
#                 torch.FloatTensor([delta_label]),
#                 torch.FloatTensor([end_label])
#             )
#
#     train_ds = MonthEndDataset(train_samples, args.seq_len, args.pred_len)
#     val_ds = MonthEndDataset(val_samples, args.seq_len, args.pred_len)
#     test_ds = MonthEndDataset(test_samples, args.seq_len, args.pred_len)
#
#     # 训练集加权采样（季末/年末提升权重）
#     weights = []
#     for _, x_mark, _, _ in train_samples:
#         # 无手工sin/cos特征，统一基准权重1.0
#         if x_mark is None:
#             weights.append(1.0)
#             continue
#
#         # ========== 1. 反推月份，计算月份基础权重 ==========
#         ms, mc = x_mark[-1][0], x_mark[-1][1]
#         rad = np.arctan2(ms, mc)
#         m = int(np.round((rad / (2 * np.pi)) * 12) + 1)
#         if m == 12:
#             month_w = 1.5
#         elif m in [3, 6, 9]:
#             month_w = 1.3
#         else:
#             month_w = 1.0
#
#         # ========== 2. 反推窗口终点当日日期day(1~20)，计算日期权重 ==========
#         ds, dc = x_mark[-1][6], x_mark[-1][7]
#         day_rad = np.arctan2(ds, dc)
#         day = int(np.round((day_rad / (2 * np.pi)) * 31) + 1)
#         # 限制区间1~20，防止偏移样本超出范围
#         day = np.clip(day, 1, 20)
#         # 线性权重：1号1.0，20号1.5
#         day_w = 1.0 + (day - 1) / 19 * 0.5
#
#         # ========== 3. 复合总权重 ==========
#         total_w = month_w * day_w
#         weights.append(total_w)
#     sampler = WeightedRandomSampler(weights, len(train_samples), replacement=True)
#
#     train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=False)
#     val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)
#     test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)
#
#     return train_loader, val_loader, test_loader, train_mean, train_std
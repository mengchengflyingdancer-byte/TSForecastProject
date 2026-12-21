import pandas as pd
import numpy as np
from typing import List, Optional

def build_balance_features(df_daily: pd.DataFrame,
                           df_monthly: pd.DataFrame,
                           k_range: range = range(2, 21),
                           max_yoy_years: int = 3) -> pd.DataFrame:
    """
    根据日余额和月末余额表，生成多观察点(k)的余额特征矩阵。

    参数
    ----------
    df_daily : pd.DataFrame
        必须包含列: 'date', 'balance'，以及之前生成的日历特征（如is_workday等）。
        若无日历特征，部分依赖工作日的特征将返回NaN，不影响其他特征。
        数据需按日期升序排序，且无重复日期。
    df_monthly : pd.DataFrame
        必须包含列: 'date'（月末日期）, 'month_end_balance'。
    k_range : range
        观察点的k值范围，默认2~20。
    max_yoy_years : int
        用于计算过去N年同期平均特征的年数，默认3。

    返回
    ----------
    pd.DataFrame
        每一行代表一个 (年份, 月份, k) 的样本，包含所有余额特征。
        特征名前缀规则:
          - mtd_* : 本月截至k日的统计
          - yoy_* : 去年同期相关
          - avg3y_* : 过去3年同期平均
          - mom_* : 上月同期相关
    """
    # 确保日期列是datetime类型
    df_daily = df_daily.copy()
    df_monthly = df_monthly.copy()
    df_daily['date'] = pd.to_datetime(df_daily['date'])
    df_monthly['date'] = pd.to_datetime(df_monthly['date'])

    # 从日数据中提取年、月、日方便分组
    df_daily['year'] = df_daily['date'].dt.year
    df_daily['month'] = df_daily['date'].dt.month
    df_daily['day'] = df_daily['date'].dt.day

    # 将月末余额表关联年月，方便查找
    df_monthly['year'] = df_monthly['date'].dt.year
    df_monthly['month'] = df_monthly['date'].dt.month

    # 初始化结果列表
    samples = []

    # 遍历所有月份，从第二个完整月份开始（需要上月数据）
    # 获取所有有日数据的 (year, month) 组合
    ym_list = df_daily[['year', 'month']].drop_duplicates().sort_values(['year', 'month']).values

    for year, month in ym_list:
        # ---- 获取当月日数据 ----
        mask_month = (df_daily['year'] == year) & (df_daily['month'] == month)
        df_cur_month = df_daily[mask_month].sort_values('day')
        if df_cur_month.empty:
            continue

        # 该月总天数
        days_in_month = len(df_cur_month)
        # 该月月末余额
        month_end_row = df_monthly[(df_monthly['year'] == year) & (df_monthly['month'] == month)]
        if month_end_row.empty:
            continue
        month_end_balance = month_end_row['month_end_balance'].values[0]

        # ---- 获得上月日数据及月末余额 ----
        prev_month = month - 1 if month > 1 else 12
        prev_year = year if month > 1 else year - 1
        df_prev_month = df_daily[(df_daily['year'] == prev_year) & (df_daily['month'] == prev_month)].sort_values('day')
        prev_end_row = df_monthly[(df_monthly['year'] == prev_year) & (df_monthly['month'] == prev_month)]
        if prev_end_row.empty:
            prev_end_balance = np.nan
        else:
            prev_end_balance = prev_end_row['month_end_balance'].values[0]

        # ---- 预先计算当月完整序列统计(用于部分特征) ----
        cur_full_series = df_cur_month['balance'].values
        cur_full_inflow_total = month_end_balance - cur_full_series[0]  # 全月净流入

        # ---- 对每个k生成样本 ----
        for k in k_range:
            if k > days_in_month or k < 1:
                continue
            feat = {}
            feat['year'] = year
            feat['month'] = month
            feat['k'] = k
            feat['month_id'] = f"{year}-{month:02d}"  # 分组标识

            # 当前观察日的日期
            obs_date = df_cur_month.iloc[k-1]['date']
            bal_k = df_cur_month.iloc[k-1]['balance']

            # ============== A. 当月特征 ==============
            front_series = cur_full_series[:k]  # 1~k日
            back_series = cur_full_series[k:]   # k+1~月末（仅用于计算后程比率，但不能作为输入特征，因为预测时不可见）
            # 注意：后程数据在真实预测时不可见，此处仅在计算“实际翘尾”作为目标或评估用，但作为输入特征时绝对不能包含。
            # 因此我们只计算历史对比特征，本月的后程信息不会放入特征，除非是目标变量。
            # 以下特征仅基于前k天
            feat['mtd_avg_bal'] = np.mean(front_series)
            feat['mtd_cum_inflow'] = bal_k - cur_full_series[0]          # 截至k日的累计净流入
            feat['mtd_std'] = np.std(front_series)
            if k >= 2:
                feat['mtd_trend'] = np.polyfit(np.arange(k), front_series, 1)[0]
            else:
                feat['mtd_trend'] = 0.0
            # 最近3个工作日净流入均值（需要工作日标记）
            if 'is_workday' in df_cur_month.columns:
                workday_mask = df_cur_month.iloc[:k]['is_workday'] == 1
                workday_bal = df_cur_month.iloc[:k].loc[workday_mask, 'balance'].tail(3)
                if len(workday_bal) >= 2:
                    feat['recent_3workday_avg_inflow'] = workday_bal.diff().mean()
                else:
                    feat['recent_3workday_avg_inflow'] = np.nan
            else:
                # 没有工作日标记时，直接用最近3天
                recent3 = front_series[-3:]
                feat['recent_3workday_avg_inflow'] = np.mean(np.diff(recent3)) if len(recent3) >= 2 else np.nan

            feat['bal_k'] = bal_k
            feat['bal_k_ratio_to_first'] = bal_k / cur_full_series[0] if cur_full_series[0] != 0 else np.nan

            # ---- 与上月月末余额对比 ----
            if not np.isnan(prev_end_balance):
                feat['prev_end_balance'] = prev_end_balance
                feat['cum_inflow_vs_prev_end'] = bal_k - prev_end_balance
            else:
                feat['prev_end_balance'] = np.nan
                feat['cum_inflow_vs_prev_end'] = np.nan

            # ============== B. 去年同期特征（YoY） ==============
            last_year = year - 1
            df_last_year_month = df_daily[(df_daily['year'] == last_year) & (df_daily['month'] == month)]
            last_year_end_row = df_monthly[(df_monthly['year'] == last_year) & (df_monthly['month'] == month)]
            if not last_year_end_row.empty:
                last_year_end_bal = last_year_end_row['month_end_balance'].values[0]
            else:
                last_year_end_bal = np.nan

            if not df_last_year_month.empty and len(df_last_year_month) >= k:
                ly_series = df_last_year_month['balance'].values
                ly_front = ly_series[:k]
                ly_back = ly_series[k:]
                ly_full_series = ly_series
                ly_first_bal = ly_series[0]

                feat['yoy_front_avg_bal'] = np.mean(ly_front)
                feat['yoy_front_cum_inflow'] = ly_front[-1] - ly_first_bal
                feat['yoy_front_trend'] = np.polyfit(np.arange(k), ly_front, 1)[0] if k >= 2 else 0.0

                # 去年同期后程特征（已知历史）
                if len(ly_back) > 0:
                    feat['yoy_back_avg_bal'] = np.mean(ly_back)
                    feat['yoy_back_cum_inflow'] = last_year_end_bal - ly_front[-1] if not np.isnan(last_year_end_bal) else np.nan
                    feat['yoy_back_trend'] = np.polyfit(np.arange(len(ly_back)), ly_back, 1)[0] if len(ly_back) >= 2 else 0.0
                    feat['yoy_back_volatility'] = np.std(ly_back)
                    feat['yoy_back_max_daily_inflow'] = np.max(np.diff(ly_back)) if len(ly_back) >= 2 else 0.0
                else:
                    feat['yoy_back_avg_bal'] = np.nan
                    feat['yoy_back_cum_inflow'] = 0.0
                    feat['yoy_back_trend'] = 0.0
                    feat['yoy_back_volatility'] = 0.0
                    feat['yoy_back_max_daily_inflow'] = 0.0

                # 去年同期全月统计
                feat['yoy_full_avg_bal'] = np.mean(ly_full_series)
                feat['yoy_full_inflow_total'] = last_year_end_bal - ly_first_bal if not np.isnan(last_year_end_bal) else np.nan

                # 翘尾比率：后程净流入占全月净流入比例
                if feat['yoy_full_inflow_total'] not in [0, np.nan] and not np.isnan(feat['yoy_back_cum_inflow']):
                    feat['yoy_back_inflow_ratio'] = feat['yoy_back_cum_inflow'] / feat['yoy_full_inflow_total']
                else:
                    feat['yoy_back_inflow_ratio'] = np.nan

                # 去年同观察点余额到月末的增长率
                if ly_front[-1] != 0 and not np.isnan(last_year_end_bal):
                    feat['yoy_k_to_end_growth'] = (last_year_end_bal / ly_front[-1]) - 1
                else:
                    feat['yoy_k_to_end_growth'] = np.nan

                # 今年前k天 vs 去年同期的比率
                feat['yoy_front_avg_ratio'] = feat['mtd_avg_bal'] / feat['yoy_front_avg_bal'] if feat['yoy_front_avg_bal'] != 0 else np.nan
                feat['yoy_front_cum_inflow_ratio'] = feat['mtd_cum_inflow'] / feat['yoy_front_cum_inflow'] if feat['yoy_front_cum_inflow'] not in [0, np.nan] else np.nan
            else:
                # 无去年数据则留空
                for col in ['yoy_front_avg_bal', 'yoy_front_cum_inflow', 'yoy_front_trend',
                            'yoy_back_avg_bal', 'yoy_back_cum_inflow', 'yoy_back_trend',
                            'yoy_back_volatility', 'yoy_back_max_daily_inflow',
                            'yoy_full_avg_bal', 'yoy_full_inflow_total',
                            'yoy_back_inflow_ratio', 'yoy_k_to_end_growth',
                            'yoy_front_avg_ratio', 'yoy_front_cum_inflow_ratio']:
                    feat[col] = np.nan

            # ============== C. 过去N年同期平均特征 (avg3y) ==============
            avg3y_feats = {
                'avg3y_back_avg_bal': [],
                'avg3y_back_cum_inflow': [],
                'avg3y_back_inflow_ratio': [],
                'avg3y_k_to_end_growth': [],
                'avg3y_front_avg_bal': [],
                'avg3y_front_cum_inflow': []
            }
            for y_offset in range(1, max_yoy_years + 1):
                y = year - y_offset
                df_h = df_daily[(df_daily['year'] == y) & (df_daily['month'] == month)]
                h_end_row = df_monthly[(df_monthly['year'] == y) & (df_monthly['month'] == month)]
                if df_h.empty or len(df_h) < k:
                    continue
                h_series = df_h['balance'].values
                h_front = h_series[:k]
                h_back = h_series[k:]
                h_end_bal = h_end_row['month_end_balance'].values[0] if not h_end_row.empty else np.nan
                h_first_bal = h_series[0]

                avg3y_feats['avg3y_front_avg_bal'].append(np.mean(h_front))
                avg3y_feats['avg3y_front_cum_inflow'].append(h_front[-1] - h_first_bal)

                if len(h_back) > 0 and not np.isnan(h_end_bal):
                    back_avg = np.mean(h_back)
                    back_cum = h_end_bal - h_front[-1]
                    avg3y_feats['avg3y_back_avg_bal'].append(back_avg)
                    avg3y_feats['avg3y_back_cum_inflow'].append(back_cum)
                    total_inflow = h_end_bal - h_first_bal
                    if total_inflow != 0:
                        avg3y_feats['avg3y_back_inflow_ratio'].append(back_cum / total_inflow)
                    if h_front[-1] != 0:
                        avg3y_feats['avg3y_k_to_end_growth'].append((h_end_bal / h_front[-1]) - 1)
                # else 不添加

            # 计算平均值
            for key, val_list in avg3y_feats.items():
                if val_list:
                    feat[key] = np.mean(val_list)
                else:
                    feat[key] = np.nan

            # ============== D. 上月同期特征 (MoM) ==============
            if not df_prev_month.empty and len(df_prev_month) >= k:
                pm_series = df_prev_month['balance'].values
                pm_front = pm_series[:k]
                pm_back = pm_series[k:]
                pm_first_bal = pm_series[0]
                pm_end_bal = prev_end_balance

                feat['mom_front_avg_bal'] = np.mean(pm_front)
                feat['mom_front_cum_inflow'] = pm_front[-1] - pm_first_bal
                if k >= 2:
                    feat['mom_front_trend'] = np.polyfit(np.arange(k), pm_front, 1)[0]
                else:
                    feat['mom_front_trend'] = 0.0

                # 上月后程
                if len(pm_back) > 0 and not np.isnan(pm_end_bal):
                    feat['mom_back_avg_bal'] = np.mean(pm_back)
                    feat['mom_back_cum_inflow'] = pm_end_bal - pm_front[-1]
                    feat['mom_back_trend'] = np.polyfit(np.arange(len(pm_back)), pm_back, 1)[0] if len(pm_back) >= 2 else 0.0
                    # 上月翘尾幅度（从k天到月末增长率）
                    if pm_front[-1] != 0:
                        feat['mom_k_to_end_growth'] = (pm_end_bal / pm_front[-1]) - 1
                    else:
                        feat['mom_k_to_end_growth'] = np.nan
                    # 上月后程占全月净流入比例
                    pm_full_inflow = pm_end_bal - pm_first_bal if not np.isnan(pm_end_bal) else np.nan
                    if pm_full_inflow not in [0, np.nan]:
                        feat['mom_back_inflow_ratio'] = feat['mom_back_cum_inflow'] / pm_full_inflow
                    else:
                        feat['mom_back_inflow_ratio'] = np.nan
                else:
                    feat['mom_back_avg_bal'] = np.nan
                    feat['mom_back_cum_inflow'] = np.nan
                    feat['mom_back_trend'] = np.nan
                    feat['mom_k_to_end_growth'] = np.nan
                    feat['mom_back_inflow_ratio'] = np.nan

                # 环比对比特征
                feat['mom_front_avg_bal_ratio'] = feat['mtd_avg_bal'] / feat['mom_front_avg_bal'] if feat['mom_front_avg_bal'] != 0 else np.nan
                feat['mom_front_cum_inflow_diff'] = feat['mtd_cum_inflow'] - feat['mom_front_cum_inflow']
                if 'mom_front_trend' in feat and not np.isnan(feat['mom_front_trend']):
                    feat['mom_front_trend_diff'] = feat['mtd_trend'] - feat['mom_front_trend']
                else:
                    feat['mom_front_trend_diff'] = np.nan

                # 上月整体余额水平（月末）
                if not np.isnan(pm_end_bal):
                    feat['mom_end_balance'] = pm_end_bal
                    feat['mom_full_inflow'] = pm_end_bal - pm_first_bal
                else:
                    feat['mom_end_balance'] = np.nan
                    feat['mom_full_inflow'] = np.nan
            else:
                for col in ['mom_front_avg_bal', 'mom_front_cum_inflow', 'mom_front_trend',
                            'mom_back_avg_bal', 'mom_back_cum_inflow', 'mom_back_trend',
                            'mom_k_to_end_growth', 'mom_back_inflow_ratio',
                            'mom_front_avg_bal_ratio', 'mom_front_cum_inflow_diff', 'mom_front_trend_diff',
                            'mom_end_balance', 'mom_full_inflow']:
                    feat[col] = np.nan

            # ============== 月末余额目标变量(仅用于训练，不参与特征) ==============
            feat['Y'] = month_end_balance
            samples.append(feat)

    return pd.DataFrame(samples)
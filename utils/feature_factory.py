import itertools
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings("ignore")

FIX_MONTH_DAY = 20  # 当月固定参考日20号
ROLL_WINDOWS_BASE = [3,5,7,9,11,13]  # 基础滑动窗口序列
VOL_WINDOWS = list(range(3,31,2)) + [30]  # 波动率窗口：3,5...27,30
DEV_WINDOWS = VOL_WINDOWS  # 偏离度窗口与波动率一致
EPS = 1e-8  # 防除0极小值



"""
    特征加工函数
"""
def generate_deposit_structure_features(df, cols=["balance_A", "balance_B", "balance_C", "balance_D"]):
    """
    存款结构特征：占比、占比斜率、HHI指数、两两科目比值、比值斜率
    :param df: 原始日度时序df
    :param cols: 所有存款科目余额列
    :return: 附加结构特征后的df
    """
    df = df.copy()
    # 1. 计算总余额
    df["total_balance"] = df[cols].sum(axis=1)

    # ============ 1. 各科目余额占比 + 占比时序斜率 ============
    ratio_cols = []
    for col in cols:
        feat_ratio = f"ratio_{col}"
        df[feat_ratio] = df[col] / (df["total_balance"] + EPS)
        ratio_cols.append(feat_ratio)

        # 占比序列斜率
        feat_slope = f"slope_{feat_ratio}"
        df[feat_slope] = rolling_slope(df[feat_ratio], window=30)

    # ============ 2. 赫芬达尔指数 HHI ============
    df["hhi_index"] = sum([df[f"ratio_{c}"] ** 2 for c in cols])

    # ============ 3. 全部两两科目比值 X/Y + 比值斜率 ============
    pair_list = list(itertools.product(cols, cols))
    for x_col, y_col in pair_list:
        if x_col == y_col:
            continue
        # 两两余额比值（等价于占比之比）
        pair_feat = f"ratio_{x_col}_div_{y_col}"
        df[pair_feat] = df[x_col] / (df[y_col] + EPS)

        # 两两比值的时序斜率
        slope_feat = f"slope_{pair_feat}"
        df[slope_feat] = rolling_slope(df[pair_feat], window=30)

    return df



def generate_deposit_features(raw_df: pd.DataFrame, balance_col="balance", date_col="date") -> pd.DataFrame:
    """
    存款时序特征统一加工入口
    :param raw_df: 原始日粒度df，含date、balance_col
    :param balance_col: 余额字段，支持"balance_A"/"balance_B"多分项复用
    :param date_col: 日期字段
    :return: 附加全部特征的完整DataFrame
    """
    df = check_df_valid(raw_df, date_col, balance_col)
    # print('df:{}'.format(df.head(10)))
    bal = df[balance_col]
    ym_group = "year_month"

    # ====================== 1. 前置辅助指标预计算 ======================
    # 1.1 上月末余额匹配
    month_end_ref = get_month_end_df(df, date_col, balance_col)
    df = df.merge(month_end_ref, left_on=ym_group, right_on="last_year_month", how="left")
    df["last_month_end_balance"] = df["last_month_end_balance"].fillna(bal)
    # print('df:{}'.format(df.head(63)))

    # 1.2 当月20日余额匹配
    m20_ref = get_month_20_df(df, date_col, balance_col)
    df = df.merge(m20_ref, on=ym_group, how="left")
    df["m20_balance"] = df["m20_balance"].fillna(bal)

    # 1.3 上月均值（按月分组均值，shift1得到上月基准）
    month_mean = df.groupby(ym_group)[balance_col].mean().reset_index().rename(columns={balance_col: "last_month_mean"})
    month_mean["last_year_month"] = month_mean[ym_group].shift(-1)
    df = df.merge(month_mean[["last_year_month", "last_month_mean"]], left_on=ym_group, right_on="last_year_month", how="left")
    df["last_month_mean"] = df["last_month_mean"].fillna(bal)

    # 1.4 去年同期余额匹配
    ly_ref = get_same_period_last_year(df, date_col, balance_col)
    # print('df:{}'.format(df.tail(33)))
    df = df.merge(ly_ref, left_on=["year", "month", "day", "md_key"], right_on=["curr_year", "month", "day", "md_key"], how="left")
    df['ly_balance'] = df['ly_balance'].fillna(method='ffill')

    # 1.5 按月分组累计变化、累计净流入
    df["month_cum_change"] = df.groupby(ym_group, group_keys=False).apply(lambda x: calc_cum_change(x, balance_col)).values
    df["month_cum_net_in"] = df.groupby(ym_group, group_keys=False).apply(lambda x: calc_cum_net_in(x, balance_col)).values
    # print('df:{}'.format(df.head(33)))

    # 1.6 当月20日累计变化基准
    m20_cum_ref = df[df["day"] == FIX_MONTH_DAY][[ym_group, "month_cum_change"]].rename(columns={"month_cum_change": "m20_cum_change"})
    df = df.merge(m20_cum_ref, on=ym_group, how="left")
    df["m20_cum_change"] = df["m20_cum_change"].fillna(df["month_cum_change"])

    # ====================== 特征组1：当前值相对上月末相对值系列 ======================
    # 1. 当前值相对上月末相对值
    df["feat_1_rel_lastm_end"] = (bal - df["last_month_end_balance"]) / df["last_month_end_balance"]
    # 2. 相对上月末相对值序列斜率（全月滚动斜率，窗口=当月天数，统一用30滚动）[此处不一定为30，可为多个窗口]
    df["feat_2_rel_lastm_end_slope"] = rolling_slope(df["feat_1_rel_lastm_end"], window=30)
    # 3. 相对上月末相对值时点均值（按月累计均值）
    df["feat_3_rel_lastm_end_point_mean"] = rolling_mean_point(df[[ym_group,"feat_1_rel_lastm_end"]], ym_group)
    # 4. 相对上月末相对值 - 时点均值
    df["feat_4_rel_lastm_end_sub_mean"] = df["feat_1_rel_lastm_end"] - df["feat_3_rel_lastm_end_point_mean"]

    # ====================== 特征组2：累计平均值系列 ======================
    # 5. 当前值累计平均值（全历史累计均值）
    df["feat_5_cum_mean"] = bal.expanding().mean()
    # 6. 累计平均值序列斜率
    df["feat_6_cum_mean_slope"] = rolling_slope(df["feat_5_cum_mean"], window=30)
    # 7. 当前值 - 累计平均值
    df["feat_7_bal_sub_cum_mean"] = bal - df["feat_5_cum_mean"]
    # 8. (当前值-累计平均值)斜率
    df["feat_8_bal_sub_cum_mean_slope"] = rolling_slope(df["feat_7_bal_sub_cum_mean"], window=30)

    # ====================== 特征组3：相对当月20日均值变化值系列 ======================
    # 9. 当前值相对当月20日均值变化值
    df["feat_9_rel_m20_change"] = (bal - df["m20_balance"]) / df["m20_balance"]
    # 10. 当月20日变化值序列斜率
    df["feat_10_rel_m20_slope"] = rolling_slope(df["feat_9_rel_m20_change"], window=30)
    # 11. 当月20日变化值时点均值
    df["feat_11_rel_m20_point_mean"] = rolling_mean_point(df[[ym_group, "feat_9_rel_m20_change"]], ym_group)
    # 12. 当月20日变化值 - 时点均值
    df["feat_12_rel_m20_sub_mean"] = df["feat_9_rel_m20_change"] - df["feat_11_rel_m20_point_mean"]

    # ====================== 特征组4：相对上月均值变化值系列 ======================
    # 13. 当前值相对上月均值变化值
    df["feat_13_rel_lastm_mean_change"] = (bal - df["last_month_mean"]) / df["last_month_mean"]
    # 14. 相对上月均值变化值序列斜率
    df["feat_14_rel_lastm_mean_slope"] = rolling_slope(df["feat_13_rel_lastm_mean_change"], window=30)
    # 15. 相对上月均值变化值时点均值
    df["feat_15_rel_lastm_mean_point_mean"] = rolling_mean_point(df[[ym_group, "feat_13_rel_lastm_mean_change"]], ym_group)
    # 16. 相对上月均值变化值 - 当月20日均值变化值时点均值
    df["feat_16_rel_lastm_sub_m20_mean"] = df["feat_13_rel_lastm_mean_change"] - df["feat_11_rel_m20_point_mean"]

    # ====================== 特征组5-10：滑动窗口3/5/7/9/11/13均值相对变化系列 ======================
    # 窗口映射关系：feat前缀、窗口、基准均值时点均值字段
    roll_configs = [
        (17, 3, "roll3_mean"),
        (21, 5, "roll5_mean"),
        (25, 7, "roll7_mean"),
        (29, 9, "roll9_mean"),
        (33, 11, "roll11_mean"),
        (37, 13, "roll13_mean"),
    ]
    # 预计算各窗口滚动均值
    for w in ROLL_WINDOWS_BASE:
        df[f"roll{w}_mean"] = bal.rolling(window=w).mean()
    # 批量生成窗口特征
    for feat_start, w, roll_col in roll_configs:
        # 1. 当前值相对滑动窗口w均值的变化值
        df[f"feat_{feat_start}_rel_roll{w}_change"] = (bal - df[roll_col]) / df[roll_col]
        # 2. 序列斜率
        df[f"feat_{feat_start+1}_rel_roll{w}_slope"] = rolling_slope(df[f"feat_{feat_start}_rel_roll{w}_change"], window=30)
        # 3. 时点均值（按月累计均值）
        df[f"feat_{feat_start+2}_rel_roll{w}_point_mean"] = rolling_mean_point(df[[ym_group, f"feat_{feat_start}_rel_roll{w}_change"]], ym_group)
        # 4. 当前相对窗口w变化值 - 窗口3时点均值
        df[f"feat_{feat_start+3}_rel_roll{w}_sub_roll3_mean"] = df[f"feat_{feat_start}_rel_roll{w}_change"] - df["feat_19_rel_roll3_point_mean"]

    # ====================== 特征组11：多窗口波动率系列 ======================
    vol_feat_map = {}
    for idx, w in enumerate(VOL_WINDOWS):
        feat_id = 41 + idx
        df[f"feat_{feat_id}_vol_{w}d"] = calc_volatility(bal, window=w)
        vol_feat_map[w] = f"feat_{feat_id}_vol_{w}d"
    # 近0-30日波动率序列斜率（取30窗口滚动斜率）
    df["feat_55_vol_0_30_slope"] = rolling_slope(df[vol_feat_map[30]], window=30)

    # ====================== 特征组12：多窗口偏离度系列 ======================
    dev_feat_map = {}
    for idx, w in enumerate(DEV_WINDOWS):
        feat_id = 56 + idx
        df[f"feat_{feat_id}_dev_{w}d"] = calc_deviation(bal, window=w)
        dev_feat_map[w] = f"feat_{feat_id}_dev_{w}d"
    # 近0-30日偏离率序列斜率
    df["feat_70_dev_0_30_slope"] = rolling_slope(df[dev_feat_map[30]], window=30)

    # ====================== 特征组13：当月20日累计变化占比系列 ======================
    # 71. 当前累计变化相对当月20日累计变化占比
    df["feat_71_cum_chg_m20_ratio"] = df["month_cum_change"] / df["m20_cum_change"]
    df["feat_71_cum_chg_m20_ratio"] = df["feat_71_cum_chg_m20_ratio"].replace([np.inf, -np.inf], np.nan).fillna(0)
    # 72. 占比序列斜率
    df["feat_72_cum_chg_m20_ratio_slope"] = rolling_slope(df["feat_71_cum_chg_m20_ratio"], window=30)
    # 73. 占比时点均值
    df["feat_73_cum_chg_m20_ratio_mean"] = rolling_mean_point(df[[ym_group, "feat_71_cum_chg_m20_ratio"]], ym_group)
    # 74. 占比 - 占比均值
    df["feat_74_cum_chg_m20_ratio_sub_mean"] = df["feat_71_cum_chg_m20_ratio"] - df["feat_73_cum_chg_m20_ratio_mean"]

    # 75. 生成去年同期9项特征
    df = build_last_year_features(df, prefix="ly_year", bal_series=bal, ym_group=ym_group, balance_col=balance_col)
    # 76. 生成上月同日同期9项特征
    df = build_last_month_same_day_features(df, prefix="lm_sameday", bal_series=bal, ym_group=ym_group,
                                            balance_col=balance_col)
    print(df.tail(34))
    return df

def build_last_year_features(df_in, prefix: str, bal_series: pd.Series, ym_group: str, balance_col: str):
    d = df_in.copy()
    bal = bal_series

    # S1 去年同期差额
    d[f"{prefix}_1_ly_k_diff"] = (bal - d["ly_balance"]).fillna(0)

    # 初始化所有待计算字段为空列
    col_net_rate = f"{prefix}_2_ly_back_net_rate"
    col_growth = f"{prefix}_3_ly_back_growth"
    col_net_diff = f"{prefix}_4_k_net_diff"
    col_slope = f"{prefix}_5_ly_back_slope"
    col_rel_chg = f"{prefix}_6_ly_back_rel_end_chg"

    d[col_net_rate] = np.nan
    d[col_growth] = np.nan
    d[col_net_diff] = np.nan
    d[col_slope] = np.nan
    d[col_rel_chg] = np.nan

    # ========== 按月循环遍历，每个月取整块子DataFrame，不再用groupby.transform ==========
    for (year, month), g in d.groupby(["year", "month"]):
        g = g.sort_values("day").reset_index(drop=False)
        g_idx = g.index
        ly_vals = g["ly_balance"].values
        curr_vals = g[balance_col].values
        day_arr = g["day"].values

        ly_diff = np.diff(ly_vals, prepend=ly_vals[0])
        total_ly_net = ly_diff.sum()
        curr_diff = np.diff(curr_vals, prepend=curr_vals[0])

        ly_month_end = ly_vals[-1]

        res_net_rate = []
        res_growth = []
        res_netdiff = []
        res_slope = []
        res_relchg = []

        for i, k in enumerate(day_arr):
            # S2 后程净流入率
            back_mask = day_arr >= k
            back_net = ly_diff[back_mask].sum()
            rate = back_net / (total_ly_net + EPS)
            res_net_rate.append(rate)

            # S3 月末增长率
            ly_k_val = ly_vals[i]
            growth = (ly_month_end / (ly_k_val + EPS)) - 1
            res_growth.append(growth)

            # S4 净流入差值
            curr_k_sum = curr_diff[day_arr <= k].sum()
            ly_k_sum = ly_diff[day_arr <= k].sum()
            res_netdiff.append(curr_k_sum - ly_k_sum)

            # S5 后程斜率
            back_ly = ly_vals[day_arr >= k]
            if len(back_ly) < 2:
                sl = 0.0
            else:
                sl = rolling_slope(pd.Series(back_ly), window=len(back_ly)).iloc[-1]
            res_slope.append(sl)

            # S6 相对月末变化
            relchg = (ly_vals[i] - ly_month_end) / (ly_month_end + EPS)
            res_relchg.append(relchg)

        # 写回原df对应行
        d.loc[g_idx, col_net_rate] = res_net_rate
        d.loc[g_idx, col_growth] = res_growth
        d.loc[g_idx, col_net_diff] = res_netdiff
        d.loc[g_idx, col_slope] = res_slope
        d.loc[g_idx, col_rel_chg] = res_relchg

    # S7~S9 全局时序指标
    d[f"{prefix}_7_ly_back_rel_end_slope"] = rolling_slope(d[col_rel_chg], window=30).fillna(0)
    d[f"{prefix}_8_ly_back_rel_end_mean"] = rolling_mean_point(d[[ym_group, col_rel_chg]], ym_group).fillna(0)
    d[f"{prefix}_9_ly_back_rel_end_sub_mean"] = (d[col_rel_chg] - d[f"{prefix}_8_ly_back_rel_end_mean"]).fillna(0)

    return d


def build_last_month_same_day_features(df_in, prefix: str, bal_series: pd.Series, ym_group: str, balance_col: str):
    """
    【上月同日同期特征组】9项指标，k=当日day动态取值
    指标口径与去年同期完全对齐，基准替换为【上月同月同日】余额
    :param df_in: 主数据df副本
    :param prefix: 字段前缀 lm_sameday
    :param bal_series: 当前余额序列 df[balance_col]
    :param ym_group: 年月分组字段 year_month
    :param balance_col: 余额列名
    :return: 附加上月同日同期特征的df
    """
    d = df_in.copy()
    bal = bal_series
    EPS = 1e-8

    # 匹配上月同日余额
    d['prev_month_date'] = d['date'] - pd.DateOffset(months=1)
    prev_balance = d[['date', balance_col]].copy()
    prev_balance.columns = ['prev_month_date', 'lm_balance']
    d = d.merge(prev_balance, on='prev_month_date', how='left')

    # 获取上月月初 月末数据
    d['lm_year_month'] = d['prev_month_date'].dt.to_period('M')
    lm_month_first = d.groupby('lm_year_month').first()[['lm_balance']].rename(columns={'lm_balance': 'lm_month_start_balance'})
    lm_month_last = d.groupby('lm_year_month').last()[['lm_balance']].rename(columns={'lm_balance': 'lm_month_end_balance'})
    d['lm_balance_net'] = d['lm_month_end_balance'] - d['lm_month_start_balance']
    d['lm_balance_back_net'] = d['lm_month_end_balance'] - d['lm_balance']
    # 合并到原数据（按年月匹配）
    d = d.merge(lm_month_first, left_on='lm_year_month', right_index=True, how='left')
    d = d.merge(lm_month_last, left_on='lm_year_month', right_index=True, how='left')
    print('d={}'.format(d.tail(34)))

    # S1 差额
    d[f"{prefix}_1_lm_k_diff"] = (bal - d["lm_balance"]).fillna(0)
    # S2 同期后程净流入率
    d[ f"{prefix}_2_lm_back_net_rate"] = d['lm_balance_back_net'] / d['lm_balance_net']
    # S3 同期月末的增长率
    d[f"{prefix}_3_lm_back_growth"] = d['lm_month_end_balance'] / d['lm_balance']
    # S4 当前时点净流入与上月同期净流入diff
    d[f"{prefix}_4_k_net_diff"] = "??//"

    # 预创建空列
    col_net_rate = f"{prefix}_2_lm_back_net_rate"
    col_growth = f"{prefix}_3_lm_back_growth"
    col_net_diff = f"{prefix}_4_k_net_diff"
    col_slope = f"{prefix}_5_lm_back_slope"
    col_rel_chg = f"{prefix}_6_lm_back_rel_end_chg"

    d[col_net_rate] = np.nan
    d[col_growth] = np.nan
    d[col_net_diff] = np.nan
    d[col_slope] = np.nan
    d[col_rel_chg] = np.nan

    # 按月循环计算
    for (year, month), g in d.groupby(["year", "month"]):
        g = g.sort_values("day").reset_index(drop=False)
        g_idx = g.index
        lm_vals = g["lm_balance"].values
        curr_vals = g[balance_col].values
        day_arr = g["day"].values

        lm_diff = np.diff(lm_vals, prepend=lm_vals[0])
        total_lm_net = lm_diff.sum()
        curr_diff = np.diff(curr_vals, prepend=curr_vals[0])
        lm_month_end = lm_vals[-1]

        res_net_rate = []
        res_growth = []
        res_netdiff = []
        res_slope = []
        res_relchg = []

        for i, k in enumerate(day_arr):
            # 净流入率
            back_mask = day_arr >= k
            back_net = lm_diff[back_mask].sum()
            rate = back_net / (total_lm_net + EPS)
            res_net_rate.append(rate)

            # 增长率
            lm_k_val = lm_vals[i]
            growth = (lm_month_end / (lm_k_val + EPS)) - 1
            res_growth.append(growth)

            # 净流入差值
            curr_k_sum = curr_diff[day_arr <= k].sum()
            lm_k_sum = lm_diff[day_arr <= k].sum()
            res_netdiff.append(curr_k_sum - lm_k_sum)

            # 斜率
            back_lm = lm_vals[day_arr >= k]
            if len(back_lm) < 2:
                sl = 0.0
            else:
                sl = rolling_slope(pd.Series(back_lm), window=len(back_lm)).iloc[-1]
            res_slope.append(sl)

            # 相对月末变化
            relchg = (lm_vals[i] - lm_month_end) / (lm_month_end + EPS)
            res_relchg.append(relchg)

        d.loc[g_idx, col_net_rate] = res_net_rate
        d.loc[g_idx, col_growth] = res_growth
        d.loc[g_idx, col_net_diff] = res_netdiff
        d.loc[g_idx, col_slope] = res_slope
        d.loc[g_idx, col_rel_chg] = res_relchg

    # S7~S9
    d[f"{prefix}_7_lm_back_rel_end_slope"] = rolling_slope(d[col_rel_chg], window=30).fillna(0)
    d[f"{prefix}_8_lm_back_rel_end_mean"] = rolling_mean_point(d[[ym_group, col_rel_chg]], ym_group).fillna(0)
    d[f"{prefix}_9_lm_back_rel_end_sub_mean"] = (d[col_rel_chg] - d[f"{prefix}_8_lm_back_rel_end_mean"]).fillna(0)

    return d


"""
    **** 底层算子***
"""
def check_df_valid(df: pd.DataFrame, date_col="date", balance_col="balance") -> pd.DataFrame:
    """数据合法性校验：日期转datetime、升序排序、去重、空值告警"""
    df = df.copy()
    # 日期类型转换
    df[date_col] = pd.to_datetime(df[date_col])
    # 去重
    df = df.drop_duplicates(subset=[date_col], keep="last").reset_index(drop=True)
    # 排序
    df = df.sort_values(date_col).reset_index(drop=True)
    # 缺失值检查
    null_cnt = df[balance_col].isna().sum()
    if null_cnt > 0:
        print(f"警告：{balance_col}存在{null_cnt}条空值，计算时自动填充前向值")
        df[balance_col] = df[balance_col].fillna(method="ffill")
    # 衍生年月、日、年月标签（分组必备）
    df["year"] = df[date_col].dt.year
    df["month"] = df[date_col].dt.month
    df["day"] = df[date_col].dt.day
    df["year_month"] = df[date_col].dt.to_period("M")
    df["md_key"] = df["month"].astype(str) + "-" + df["day"].astype(str)  # 月日匹配同期
    return df

def rolling_slope(series: pd.Series, window: int) -> pd.Series:
    """滚动窗口线性回归斜率算子，返回每个时点时序斜率"""
    def calc_slope(window_arr):
        x = np.arange(len(window_arr)).reshape(-1,1)
        y = window_arr
        if np.std(y) == 0:
            return 0.0
        lr = LinearRegression()
        lr.fit(x, y)
        return lr.coef_[0]
    slope_series = series.rolling(window=window).apply(calc_slope, raw=True)
    return slope_series

def rolling_mean_point(series: pd.Series, group_col: str) -> pd.Series:
    """时点均值：按月分组滚动均值（当前年月内到当日为止的均值）"""
    return series.groupby(group_col).expanding().mean().reset_index(level=0, drop=True)

def calc_volatility(series: pd.Series, window: int) -> pd.Series:
    """波动率 = 窗口标准差 / 窗口均值"""
    roll_mean = series.rolling(window=window).mean()
    roll_std = series.rolling(window=window).std()
    vol = roll_std / roll_mean
    vol = vol.replace([np.inf, -np.inf], np.nan).fillna(0)
    return vol

def calc_deviation(series: pd.Series, window: int) -> pd.Series:
    """偏离度 = (当日值 - 窗口均值) / 窗口标准差"""
    roll_mean = series.rolling(window=window).mean()
    roll_std = series.rolling(window=window).std()
    dev = (series - roll_mean) / roll_std
    dev = dev.replace([np.inf, -np.inf], np.nan).fillna(0)
    return dev

def get_month_end_df(df: pd.DataFrame, date_col="date", balance_col="balance") -> pd.DataFrame:
    """提取每月月末余额表，用于上月末相对值计算"""
    df["is_month_end"] = (df[date_col] + pd.offsets.MonthEnd(0)) == df[date_col]
    month_end_df = df[df["is_month_end"]][["year_month", balance_col]].rename(columns={balance_col: "last_month_end_balance"})
    month_end_df["last_year_month"] = month_end_df["year_month"].shift(-1)
    return month_end_df[["last_year_month", "last_month_end_balance"]]

def get_month_20_df(df: pd.DataFrame, date_col="date", balance_col="balance") -> pd.DataFrame:
    """提取每月20日余额，当月20日均值基准"""
    df_20 = df[df["day"] == FIX_MONTH_DAY][["year_month", balance_col]].rename(columns={balance_col: "m20_balance"})
    return df_20

def get_same_period_last_year(df: pd.DataFrame, date_col="date", balance_col="balance") -> pd.DataFrame:
    """匹配去年同期（同月同日）数据，用于同期类特征"""
    df_last = df.copy()
    df_last["year"] = df_last["year"] + 1
    df_last = df_last.rename(columns={
        balance_col: "ly_balance",
        "year": "curr_year",
        "month": "month",
        "day": "day",
        "md_key": "md_key"
    })[["curr_year", "month", "day", "md_key", "ly_balance"]]
    return df_last

def calc_cum_change(group_df: pd.DataFrame, balance_col: str) -> pd.Series:
    """分组内累计变化值（组内首日为基准，逐日累计差值）"""
    base = group_df[balance_col].iloc[0]
    cum_chg = group_df[balance_col] - base
    return cum_chg

def calc_cum_net_in(group_df: pd.DataFrame, balance_col: str) -> pd.Series:
    """组内累计净流入（当日-前一日余额累加）"""
    diff = group_df[balance_col].diff().fillna(0)
    cum_net = diff.cumsum()
    return cum_net
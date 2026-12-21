from utils.holiday_calendar_builder import CalendarEngine
import pandas as pd
import numpy as np
from utils.feature_factory import generate_deposit_features
# 显示全部列
pd.set_option('display.max_columns', None)
# 显示全部行
pd.set_option('display.max_rows', None)
# 列宽度不截断
pd.set_option('display.width', None)
# 单元格内容完整显示，不省略
pd.set_option('display.max_colwidth', None)


# df = pd.read_csv('data/ETTh1.csv')
# df["date"] = pd.to_datetime(df["date"]).dt.date
# df = df.drop_duplicates(subset=['date'], keep='first').reset_index(drop=True)
# df.to_csv('data/ETTh1.csv', index=False)
# print(df.head())


# def print_hi(name):
#     # 在下面的代码行中使用断点来调试脚本。
#     print(f'Hi, {name}')  # 按 ⌘F8 切换断点。

#
# # 按装订区域中的绿色按钮以运行脚本。
# if __name__ == '__main__':
#     # print_hi('PyCharm')
#     # engine = CalendarEngine('./resources/national_holidays.yaml', './resources/unofficial_shopping_festival.yaml')
#     # # print(engine.official_holidays.keys())
#     # calendar_df = engine.get_calendar([2022, 2023, 2024, 2025, 2026])
#     # print(calendar_df.tail(110))
#     # 1. 模拟测试数据
#     dates = pd.date_range(start="2024-01-01", end="2025-12-31", freq="D")
#     np.random.seed(42)
#     bal_data = np.cumsum(np.random.randn(len(dates))*100 + 5000)
#     test_df = pd.DataFrame({
#         "date": dates,
#         "balance_A": bal_data,
#         # "balance_B":bal_data + np.random.randn(len(dates))*50,
#         "balance_B": bal_data * 0.8 + np.random.randn(len(dates))*30
#     })
#
#     # print('--test_df.head: ', test_df.head(20))
#     # 2. 加工A项余额全部特征
#     df_A = generate_deposit_features(test_df, balance_col="balance_A", date_col="date")
#     # # 3. 加工B项余额全部特征（复用同一套函数，无需修改逻辑）
#     # df_B = generate_deposit_features(test_df, balance_col="balance_B", date_col="date")
#
#     print("A项特征字段总数：", len([c for c in df_A.columns if c.startswith("feat_") or c.startswith("ly_group")]))
#     print("示例特征名：", df_A.columns.tolist()[:30])



import yaml
import pandas as pd
from datetime import datetime
import re
import numpy as np

class CalendarEngine:
    """
    银行节假日日历引擎
    加载官方/非官方节假日配置，生成每日工作状态和节日标记
    """
    def __init__(self, official_yaml_path, unofficial_yaml_path=None):
        self.official_holidays = self._load_yaml(official_yaml_path)
        self.unofficial_holidays = None
        if unofficial_yaml_path:
            self.unofficial_holidays = self._load_yaml(unofficial_yaml_path)
        self._calendar_cache = {}  # key: (min_year, max_year) -> DataFrame

    @staticmethod
    def _load_yaml(path):
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    # --- 工具函数（可设为静态方法） ---
    @staticmethod
    def parse_month_day(date_str):
        if '年' in date_str:
            pattern = r"(\d{4})年(\d{1,2})月(\d{1,2})日"
            match = re.search(pattern, date_str)
            if not match:
                raise ValueError(f"无法解析日期: {date_str}")
            return int(match.group(2)), int(match.group(3))
        else:
            pattern = r"(\d{1,2})月(\d{1,2})日"
            match = re.search(pattern, date_str)
            if not match:
                raise ValueError(f"无法解析日期: {date_str}")
            return int(match.group(1)), int(match.group(2))

    @staticmethod
    def parse_vacation_range(range_str, year):
        # print('--range_str={}'.format(range_str))
        parts = range_str.split('-')
        # print('--parts[0]={}, parts[1]={}'.format(parts[0], parts[1]))
        start_m, start_d = CalendarEngine.parse_month_day(parts[0])
        end_m, end_d = CalendarEngine.parse_month_day(parts[1])
        start_date = datetime(int(year), int(start_m), int(start_d))
        end_date = datetime(int(year), int(end_m), int(end_d))
        if end_m < start_m:  # 跨年
            end_date = datetime(int(year) + 1, int(end_m), int(end_d))
        return start_date, end_date

    @staticmethod
    def parse_makeup_days(makeup_list, year):
        days = []
        for item in makeup_list:
            m = re.match(r'(\d{1,2}月\d{1,2}日)', item)
            if m:
                mth, day = CalendarEngine.parse_month_day(m.group(1))
                days.append(datetime(year, mth, day))
        return days

    # --- 核心构建方法 ---
    def build_calendar(self, years):
        """生成日历DataFrame（不依赖缓存）"""
        start_date = datetime(min(years), 1, 1)
        end_date = datetime(max(years), 12, 31)
        date_range = pd.date_range(start_date, end_date, freq='D')
        df = pd.DataFrame({'date': date_range})
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['weekday'] = df['date'].dt.weekday
        df['is_weekend'] = (df['weekday'] >= 5).astype(int)
        df['is_workday'] = (1 - df['is_weekend']).astype(int)

        df['is_official_holiday'] = 0
        df['holiday_name'] = ''
        df['is_makeup_workday'] = 0
        df['is_unofficial_holiday'] = 0
        df['unofficial_holiday_name'] = ''

        # 处理官方节假日
        for year in years:
            year_str = str(year)
            for holiday in self.official_holidays[year]:
                name = holiday['name']
                vacation_range = holiday.get('vacation_start_end', '')
                if vacation_range:
                    start, end = self.parse_vacation_range(vacation_range, year_str)
                    mask = (df['date'] >= start) & (df['date'] <= end)
                    df.loc[mask, 'is_official_holiday'] = 1
                    df.loc[mask & (df['is_workday'] == 1), 'is_workday'] = 0
                    df.loc[mask, 'holiday_name'] = name
                    # print(df.head())

                makeup_days = holiday.get('makeup_days', [])
                makeup_dates = self.parse_makeup_days(makeup_days, year)
                for md in makeup_dates:
                    mask_md = (df['date'] == md)
                    df.loc[mask_md, 'is_makeup_workday'] = 1
                    df.loc[mask_md, 'is_workday'] = 1

        # 处理非官方节假日
        if self.unofficial_holidays:
            for year in years:
                year_str = str(year)
                if year_str not in self.unofficial_holidays:
                    continue
                for uh in self.unofficial_holidays[year_str]:
                    name = uh['name']
                    hd_str = uh.get('holiday_date', '')
                    if not hd_str:
                        continue
                    m = re.match(r'(\d{1,2}月\d{1,2}日)', hd_str)
                    if not m:
                        continue
                    mth, day = self.parse_month_day(m.group(1))
                    target_date = datetime(year, mth, day)
                    df.loc[df['date'] == target_date, 'is_unofficial_holiday'] = 1
                    df.loc[df['date'] == target_date, 'unofficial_holiday_name'] = name
        # 每月总天数
        df['days_in_month'] = df['date'].dt.days_in_month

        # 1. 是否季度末最后一天
        df['is_quarter_end_last_day'] = (
            (df['month'].isin([3,6,9,12])) & (df['day'] == df['days_in_month'])
        ).astype(int)

        # 2. 当天到月末还剩多少天（自然日）
        df['days_to_month_end'] = df['days_in_month'] - df['day']

        # 3. 当月自然日进度百分比
        df['month_progress_natural'] = df['day'] / df['days_in_month']

        # 4. 当月工作日总数（按月计算）
        df['total_workdays_in_month'] = df.groupby(['year','month'])['is_workday'].transform('sum')

        # 5. 当月已完成工作日数（截至当天，含当天）
        df['past_workdays'] = df.groupby(['year','month'])['is_workday'].cumsum()

        # 6. 当天当月还剩多少工作日（不含当天）
        df['remaining_workdays'] = df['total_workdays_in_month'] - df['past_workdays']

        # 7. 当月工作进度百分比（可选）
        df['month_progress_workday'] = df['past_workdays'] / df['total_workdays_in_month'].replace(0, np.nan)

        return df


    def get_calendar(self, years):
        """带缓存的日历获取"""
        years = sorted(years)
        key = (years[0], years[-1])
        if key not in self._calendar_cache:
            self._calendar_cache[key] = self.build_calendar(years)
        return self._calendar_cache[key]

    # --- 特征工程辅助方法（示例） ---
    def days_to_next_holiday(self, date, holiday_names=None):
        """返回距离下一个指定节日开始的天数（可过滤节日名）"""
        cal = self.get_calendar([date.year, date.year+1])
        future = cal[(cal['date'] > date) & (cal['is_official_holiday'] == 1)]
        if holiday_names:
            future = future[future['holiday_name'].isin(holiday_names)]
        if len(future) == 0:
            return None
        return (future.iloc[0]['date'] - date).days


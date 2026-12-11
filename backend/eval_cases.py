"""评测用例：每条用例 = 数据集 + 自然语言问题 + 参考实现（标准答案）。

参考实现用与被测 Agent 完全相同的沙箱执行，其结构化输出即标准答案，
因此期望值不手写，避免抄错数字。`ordered=True` 表示结果行顺序必须一致
（排名类问题）；`expect_chart=True` 表示该用例必须产出图表。
"""
from __future__ import annotations

CASES: list[dict] = [
    # ---------- sales.csv ----------
    {"id": "s01", "dataset": "sales.csv", "question": "2025 年各地区的销售额合计分别是多少？",
     "ref": "result = df_1.groupby('region')['amount'].sum()"},
    {"id": "s02", "dataset": "sales.csv", "question": "销售额合计最高的前 3 个城市是哪些？",
     "ordered": True,
     "ref": "result = df_1.groupby('city')['amount'].sum().sort_values(ascending=False).head(3)"},
    {"id": "s03", "dataset": "sales.csv", "question": "订单总数和销售额合计分别是多少？",
     "ref": "result = {'订单数': int(len(df_1)), '销售额合计': float(df_1['amount'].sum())}"},
    {"id": "s04", "dataset": "sales.csv", "question": "各品类的销售额占比是多少？（百分比，保留两位小数）",
     "ref": "result = (df_1.groupby('category')['amount'].sum() / df_1['amount'].sum() * 100).round(2)"},
    {"id": "s05", "dataset": "sales.csv", "question": "按月份统计销售额合计（1 月到 6 月各是多少）",
     "ref": "result = df_1.assign(month=pd.to_datetime(df_1['order_date']).dt.month)"
            ".groupby('month')['amount'].sum()"},
    {"id": "s06", "dataset": "sales.csv", "question": "线上和线下渠道各有多少笔订单？",
     "ref": "result = df_1['channel'].value_counts()"},
    {"id": "s07", "dataset": "sales.csv", "question": "单笔金额最大的订单，订单编号和金额是多少？",
     "ref": "result = df_1.loc[df_1['amount'].idxmax(), ['order_id', 'amount']]"},
    {"id": "s08", "dataset": "sales.csv", "question": "各品类的平均单价是多少？",
     "ref": "result = df_1.groupby('category')['unit_price'].mean()"},
    {"id": "s09", "dataset": "sales.csv", "question": "画一张各地区销售额合计的柱状图",
     "expect_chart": True,
     "ref": "import matplotlib.pyplot as plt\n"
            "s = df_1.groupby('region')['amount'].sum()\n"
            "plt.figure()\n"
            "plt.bar(s.index, s.values)\n"
            "result = s"},
    {"id": "s10", "dataset": "sales.csv", "question": "金额大于 3000 元的订单有多少笔？",
     "ref": "result = int((df_1['amount'] > 3000).sum())"},

    # ---------- users.csv ----------
    {"id": "u01", "dataset": "users.csv", "question": "各套餐的用户数分别是多少？",
     "ref": "result = df_1['plan'].value_counts()"},
    {"id": "u02", "dataset": "users.csv", "question": "age 列有多少个缺失值？",
     "ref": "result = int(df_1['age'].isna().sum())"},
    {"id": "u03", "dataset": "users.csv", "question": "月消费最高的用户编号是哪个？",
     "ref": "result = df_1.loc[df_1['monthly_spend'].idxmax(), 'user_id']"},
    {"id": "u04", "dataset": "users.csv", "question": "用户流失率是多少？（百分比，保留两位小数）",
     "ref": "result = round(float(df_1['churned'].mean() * 100), 2)"},
    {"id": "u05", "dataset": "users.csv", "question": "各城市的用户数分别是多少？",
     "ref": "result = df_1['city'].value_counts()"},
    {"id": "u06", "dataset": "users.csv", "question": "月消费的均值和中位数分别是多少？",
     "ref": "result = {'均值': float(df_1['monthly_spend'].mean()),"
            " '中位数': float(df_1['monthly_spend'].median())}"},
    {"id": "u07", "dataset": "users.csv", "question": "各套餐的平均月消费是多少？",
     "ref": "result = df_1.groupby('plan')['monthly_spend'].mean()"},
    {"id": "u08", "dataset": "users.csv", "question": "2025 年注册的用户有多少人？",
     "ref": "result = int((pd.to_datetime(df_1['signup_date']).dt.year == 2025).sum())"},
    {"id": "u09", "dataset": "users.csv", "question": "画一张各套餐用户数的柱状图",
     "expect_chart": True,
     "ref": "import matplotlib.pyplot as plt\n"
            "s = df_1['plan'].value_counts()\n"
            "plt.figure()\n"
            "plt.bar(s.index, s.values)\n"
            "result = s"},
    {"id": "u10", "dataset": "users.csv", "question": "在年龄非空的用户中，30 岁以上的占比是多少？（百分比，保留两位小数）",
     "ref": "result = round(float((df_1['age'].dropna() > 30).mean() * 100), 2)"},

    # ---------- hr.csv ----------
    {"id": "h01", "dataset": "hr.csv", "question": "各部门的人数分别是多少？",
     "ref": "result = df_1['dept'].value_counts()"},
    {"id": "h02", "dataset": "hr.csv", "question": "各部门的平均薪资是多少？",
     "ref": "result = df_1.groupby('dept')['salary'].mean()"},
    {"id": "h03", "dataset": "hr.csv", "question": "薪资最高的员工，员工编号和薪资是多少？",
     "ref": "result = df_1.loc[df_1['salary'].idxmax(), ['emp_id', 'salary']]"},
    {"id": "h04", "dataset": "hr.csv", "question": "在职员工占比是多少？（百分比，保留两位小数）",
     "ref": "result = round(float((df_1['is_active'] == '是').mean() * 100), 2)"},
    {"id": "h05", "dataset": "hr.csv", "question": "绩效为 A 的员工平均薪资是多少？",
     "ref": "result = float(df_1.loc[df_1['performance'] == 'A', 'salary'].mean())"},
    {"id": "h06", "dataset": "hr.csv", "question": "各城市的员工数分别是多少？",
     "ref": "result = df_1['city'].value_counts()"},
    {"id": "h07", "dataset": "hr.csv", "question": "2024 年及以后入职的员工有多少人？",
     "ref": "result = int((pd.to_datetime(df_1['hire_date']).dt.year >= 2024).sum())"},
    {"id": "h08", "dataset": "hr.csv", "question": "所有员工的薪资中位数是多少？",
     "ref": "result = float(df_1['salary'].median())"},
    {"id": "h09", "dataset": "hr.csv", "question": "画一张各部门平均薪资的柱状图",
     "expect_chart": True,
     "ref": "import matplotlib.pyplot as plt\n"
            "s = df_1.groupby('dept')['salary'].mean()\n"
            "plt.figure()\n"
            "plt.bar(s.index, s.values)\n"
            "result = s"},
    {"id": "h10", "dataset": "hr.csv", "question": "已离职员工（is_active 为“否”）的平均薪资是多少？",
     "ref": "result = float(df_1.loc[df_1['is_active'] == '否', 'salary'].mean())"},
]

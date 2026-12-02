# CHARLS 第五轮（2020）接入说明

## 数据位置

本地已有官方 2020 年第五轮清洗数据：

```text
/Users/yellowich/Desktop/大创/
  中国健康与养老追踪调查数据库（2011-2020官网原始数据初步清洗后）/
    2020/
      CHARLS2020r-cleaned/
        clean_Demographic_Background.dta
        clean_Health_Status_and_Functioning.dta
        clean_Sample_Infor.dta
        clean_Weights.dta
```

项目按 `CHARLS_ROOT/2020/CHARLS2020r-cleaned` 自动定位，不复制原始数据进 Git。

## 字段映射

- 人口学：`id`、`xrage`、`xrgender`、`zredu`
- 自评健康：`da001`
- 慢性病：`da003_1_` 至 `da003_15_`
- 睡眠：`da030`
- 活动：`da032_1_` 至 `da032_3_`
- 吸烟和饮酒：`da046`、`da047`、`da051`
- ADL：`db001`、`db003`、`db005`、`db007`、`db009`、`db011`
- IADL：`db012`、`db014`、`db016`、`db018`、`db020`、`db022`
- 自评记忆：`dc006`
- 连续减 7：`dc007_1_1` 至 `dc007_5_1`
- 即时回忆：`dc012_s1` 至 `dc012_s10`
- CESD-10：`dc016` 至 `dc025`
- CESD 反向题：`dc020`、`dc023`
- 延迟回忆：`dc028_s1` 至 `dc028_s10`

## 计算规则

- 只保留年龄不少于 60 岁且 CESD-10 十题完整的受试者。
- 所有 CESD 题目中 `997`（不知道）和 `999`（拒绝回答）按缺失处理。
- 慢性病 `1=有`、`2=无`；`comorbidity_count` 统计明确报告为有的慢病数量。
- ADL/IADL 仅将“有困难但能做、需要帮助、不能完成”计为困难。
- Wave 5 统一写入 `wave=5`。

## 实际构建结果

运行：

```bash
PYTHONPATH=src /opt/anaconda3/bin/python scripts/66_build_charls_wave5.py --merge-existing
```

本次实际生成结果：

- Wave 5 可用受试者：8,365
- CESD-10 高风险：3,431
- 高风险率：41.02%
- 平均年龄：67.96 岁
- 平均共病数：2.63

与原有 Wave 1-4 合并后：

| 波次 | 年份 | 行数 | 高风险率 |
|---|---:|---:|---:|
| Wave 1 | 2011 | 6,692 | 41.44% |
| Wave 2 | 2013 | 7,545 | 32.64% |
| Wave 3 | 2015 | 9,060 | 35.45% |
| Wave 4 | 2018 | 9,639 | 38.11% |
| Wave 5 | 2020 | 8,365 | 41.02% |
| 合计 | 2011-2020 | 41,301 | - |

原 Wave 1-4 表已备份为 `data/charls_standardized_wave1_4.csv`，当前主标准表 `data/charls_standardized.csv` 已更新为 Wave 1-5。

## 使用边界

Wave 5 是同一 CHARLS 队列的后续追踪波次，不应当作为与 Wave 1-4 完全独立的受试者样本来报告。训练和评估时继续使用 `id` 分组或按波次设置时间外验证，避免同一受试者同时进入训练集和测试集造成泄漏。

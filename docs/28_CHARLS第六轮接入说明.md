# CHARLS 第六轮（2021-2023）接入说明

## 官方发布

- 发布版本：`20261110`
- 正式发布日期：2026-11-10
- 官方数据页：<https://charls.charlsdata.com/pages/data/2023-charls-wave6/zh-cn.html>
- 数据范围：2021、2022、2023 三个年度家户问卷，共 39 个主数据文件，每年 13 个
- 三年合计 18,160 名受访者；面板应答率 85.68%

## 使用边界

CHARLS 数据仅限学术研究，不得用于商业用途，不得发布、转让、出售或再分发原始微观数据。注册时需要提供真实姓名、真实工作单位和机构邮箱，并等待项目组审核。使用 CHARLS 的发表物应按官网要求致谢并引用 Zhao 等 2014 年队列介绍论文。

本项目采用的边界：

- 原始 `.dta` 和个体级派生表只保存在本机 `data/`，不进入 Git。
- 不把三个年度文件当成三个独立历史波次；三年均标记为 `wave=6`。
- 同一 `ID` 在 2021-2023 多次出现时，优先选择 CESD-10 完整且资料更完整的较新年度记录，合并后每人一行。
- CESD-10 必须十题全部有效才计分；`997`、`999` 不按 0 分处理。
- 原始数据未到位前，不使用模拟或推断值填充缺失题目。

## 已下载并校验的公开文档

目录：`data/charls/wave6/docs/`

| 文件 | MD5 |
|---|---|
| `CHARLS_W6_User_Guide_cn.pdf` | `095406b8fb1a4ce0ec9250bfc92af8fd` |
| `CHARLS_W6_Questionnaire_2021_cn.pdf` | `369fd3ff129fe5cb1067e0e681f2b870` |
| `CHARLS_W6_Questionnaire_2022_cn.pdf` | `9dc752d51814cc56bab120dc0b1aedd5` |
| `CHARLS_W6_Questionnaire_2023_cn.pdf` | `ef96281efa0a01ebb62d61a21a289c00` |
| `CHARLS_W6_CodeBook_2021.pdf` | `b83e88f23ba49b3da8060e2920fef6a5` |
| `CHARLS_W6_CodeBook_2022.pdf` | `0bfb5d6fcb28532303112fce3fd46c02` |
| `CHARLS_W6_CodeBook_2023.pdf` | `dfb5b05b944017bbd776b2f2590cfbba` |

## 原始数据目录

官方主数据需要登录 CHARLS 学术账号后下载。当前项目已接入读取逻辑，但原始数据尚未下载。登录并解压后放置为：

```text
data/charls/wave6/raw/
  2021/
    Demographics.dta
    Health_Status_and_Functioning.dta
    Cognition_Depression.dta
    其他 2021 年模块...
  2022/
    ...
  2023/
    ...
```

三个年度必须分别保留，脚本会根据目录名记录年份，再合并为同一个 `wave=6`。

## 变量映射

- 人口学：`xrage`、`xrgender`、`xredu`、`xrmaritalstatus`
- 自评健康：`da001`
- 慢性病：`da011_1_` 至 `da011_16_`
- ADL：`db001`、`db003`、`db005`、`db007`、`db009`、`db011`
- IADL：`db012`、`db014`、`db016`、`db018`、`db020`、`db022`
- 睡眠与活动：`da078`、`da082_1_` 至 `da082_3_`
- 吸烟与饮酒：`da099`、`da101`、`da108`
- 自评记忆：`dc011`
- 即时回忆：`dc039_s1` 至 `dc039_s10`
- 延迟回忆：`dc061_s1` 至 `dc061_s10`
- 连续减 7：`dc017_1` 至 `dc021_1`
- CESD-10：`dc051` 至 `dc060`
- CESD 反向计分：`dc055`、`dc058`

`wave6` 会输出 `comorbidity_count`、`adl_score`、`iadl_score`、`immediate_recall`、`delayed_recall`、`serial7`、`cesd_score` 和 `depression`。其中抑郁高风险仍沿用项目统一的 CESD-10 `>=10` 阈值。

## 构建命令

只构建第六轮：

```bash
PYTHONPATH=src /opt/anaconda3/bin/python scripts/65_build_charls_wave6.py
```

构建第六轮并合并旧波次：

```bash
PYTHONPATH=src /opt/anaconda3/bin/python scripts/65_build_charls_wave6.py --merge-existing
```

输出：

- `data/charls_wave6_standardized.csv`
- `data/charls_standardized_with_wave6.csv`（使用 `--merge-existing` 时）

旧的 `data/charls_standardized.csv` 不会被覆盖，必须通过数据质量检查和模型时间外验证后，才决定是否替换主训练表。

## 当前状态

- 公开文档：已下载，7 个 PDF 的 MD5 与官网一致。
- 2026-12-03 收到组员提供的 CHARLS 压缩包，ZIP 完整性校验通过；其中含 54 个
  Wave 6 文件，但 Wave 6 正式授权尚未确认。
- Wave 6 文件当前严格隔离：不构建标准表、不进入特征、训练、验证、前端就绪状态、
  研究指标或导出数据。压缩包审计记录为 `wave6_used: false`。
- Wave 1–5 既有授权数据继续用于当前研究；审计未授权第六轮进入模型。
- 导入代码：已完成，并通过合成 Stata 文件的字段映射与 CESD 计分测试。
- Web 与 API：保留第六轮状态和构建入口，但在授权与数据治理检查完成前不会把
  Wave 6 标记为可用证据源。

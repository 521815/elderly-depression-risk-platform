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
- 2026-12-06 项目负责人确认 Wave 6 正式获批，授权状态更新为
  `approved`，用于本项目学术研究。
- 2026-12-03 收到的 `CHARLS.zip` 完整性校验通过，含 123 个 Wave 1–5 文件、
  54 个 Wave 6 文件；第六轮文件已提取到本机受限目录并限制为 `0600`。
- 已独立构建 `data/charls_wave6_standardized.csv`：9,547 名 60 岁以上且
  CESD-10 完整的受试者，74 个字段，抑郁高风险 3,296 人，占 34.52%。
- 生成 `data/charls_standardized_with_wave6.csv`：Wave 1–6 共 50,848 条
  受试者-波次记录、15,293 名受试者；未覆盖旧主训练表。
- 导入代码：已完成，并通过合成 Stata 文件的字段映射与 CESD 计分测试。
- 修正慢病合并逻辑：同时使用 `DA011` 当年医生诊断和 `DA012` 既往医生诊断，
  慢病字段缺失率由最高 42.3% 降至 0.03%。
- `DA016` 首次诊断年份/年龄已转换并保存为每种疾病的 `onset_year` 和
  `onset_age`。多数疾病发病年份覆盖约 87%–97%；关节炎仅 9.1%，保留缺失，
  不做推断填充。
- Web 与 API 已展示授权状态、慢病字段完整率、发病时间覆盖和第六轮增量结果。

### Wave 6 训练增量

按受试者隔离固定 Wave 6 测试集，比较“仅 Wave 1–5 训练”和“加入其余 Wave 6
训练样本”：

| 模型 | 加入 Wave 6 前 AUC | 加入后 AUC | ΔAUC | 95% CI |
|---|---:|---:|---:|---|
| 逻辑回归 | 0.6953 | 0.7110 | +0.0157 | +0.0115–+0.0198 |
| 随机森林 | 0.7134 | 0.7216 | +0.0082 | +0.0045–+0.0113 |

随机森林同时改善 PR-AUC 和 Brier。逻辑回归 Brier 轻微恶化，说明排序提升不能
自动等同于概率校准提升。

### 时间外与精确发病验证

- 用 Wave 1–5 训练、Wave 6 测试时，B3T 逻辑回归 AUC `0.705`，相对 B3
  ΔAUC `+0.00892`，95% CI `+0.00404–+0.01371`。
- B4T 随机森林时间外 AUC `0.731`，相对 B4 ΔAUC `+0.00519`，
  95% CI `+0.00148–+0.00907`。
- 曾出现的 B3T AUC `0.550` 已确认是 `wave=6` 被误当作公元 6 年导致的
  年份编码 bug。修复为优先使用 `source_year` 后结果恢复，旧结果不得引用。
- 虽然轨迹增量转正，Wave 6 整体 AUC 仍低于 Wave 5，因此属于候选时间外证据，
  仍需更多独立队列确认。
- `DA016` 精确发病年龄/年份在 Wave 6 内部交叉验证中没有带来增量；加入全部
  发病字段后逻辑回归和随机森林点估计均下降，因此保留为研究变量，不进入主模型。

### 概率校准

采用 Wave 6 受试者隔离外层测试，并在训练部分再留出 20% Wave 6 校准集：

| 模型 | 方案 | AUC | Brier | ECE | 平均阈值 | F1 折均值 |
|---|---|---:|---:|---:|---:|---:|
| 逻辑回归 | 原始 + 0.5 | 0.708 | 0.225 | 0.157 | 0.500 | 0.154 |
| 逻辑回归 | Sigmoid + 验证阈值 | 0.707 | 0.197 | 0.009 | 0.286 | 0.566 |
| 随机森林 | 原始 + 0.5 | 0.718 | 0.207 | 0.094 | 0.500 | 0.135 |
| 随机森林 | Sigmoid + 验证阈值 | 0.718 | 0.194 | 0.022 | 0.318 | 0.574 |

Sigmoid 校准显著改善概率质量与阈值表现，排序基本保持。当前优先候选为
“随机森林 + Sigmoid + 校准集选阈值”，但尚未替换线上主模型。

### 活动能力字段口径

Wave 1–5 的 `mobility_score` 是 0–7 项综合活动受限分数；Wave 6 仅有
`db052`“室内行走困难”0–3，并没有同口径的七项总分。两者不能共用字段名。
因此 Wave 6 改为独立 `indoor_walking_difficulty`，`mobility_score` 保持缺失。
该修正消除了此前把均值 `1.71` 与 `0.07` 直接比较所产生的虚假最大漂移。

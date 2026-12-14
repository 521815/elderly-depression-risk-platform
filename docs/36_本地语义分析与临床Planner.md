# 本地语义分析与临床 Planner

更新日期：2026-12-14

## 为什么调整

旧链路中本地模型只负责改写规则草稿，不能影响“是否听懂、话题怎么选、下一步问什么”。因此即使措辞更自然，也不会让对话显得更智能。

新链路把本地模型放到受限理解位置：

```text
用户输入
→ 规则确定性分析
→ 仅歧义时调用本地语义模型
→ TopicDecision 仲裁
→ Clinical Planner 生成允许动作
→ 本地模型只能在允许动作中排序
→ 规则执行具体回复
→ 本地润色
→ 事实与安全校验
```

## 混合触发

以下情况直接使用规则，不调用语义模型：

- 明确睡眠、情绪、认知、用药、跌倒等词；
- 正向睡眠或日间状态；
- 明确专业医学主题；
- 安全和第三方危机；
- 短答、钟点回答；
- 高确定性纠错。

只有以下情况调用本地语义模型：

- 规则没有识别出主题；
- 用户表达较长或含糊；
- pending slot 存在，但当前文本没有明确主题；
- 用户正在请求梳理问题。

首轮 121 场景中，语义模型实际参与 10 个歧义回合，其余 121 个回合由规则直接处理。

## 结构化语义输出

本地模型只允许输出：

```json
{
  "topics": ["sleep"],
  "facts": ["睡得少", "白天累"],
  "negations": [],
  "temporal": "最近一周",
  "risk_cues": ["睡眠差"],
  "missing_info": ["frequency"],
  "confidence": 0.82
}
```

约束：

- 主题必须来自允许列表；
- 风险线索必须在原文本中有词法支持；
- 置信度低于 0.45 时不使用主题；
- JSON 不合法、服务不可用或超时时自动回退规则；
- 模型不生成诊断、建议或自由回答。

## Clinical Planner

`src/elderly_depression/dialogue_planner.py` 维护固定访谈计划。每个主题只生成允许动作，例如：

- 睡眠：睡眠类型、持续时间、频率、白天影响；
- 情绪：持续时间、功能影响、支持资源；
- 认知：起病时间、功能影响、居家安全；
- 无望/自责：频率、安全、支持；
- 躯体：部位、持续时间、功能影响、就医情况。

Planner 会排除已经收集的信息。本地动作排序器只能从候选 `action_id` 中选择，不能新增问题。

## 任务型 LoRA

训练数据：

- 语义分析：473 条；
- Planner 动作排序：456 条；
- 总计：818 训练、111 验证、32 测试。

配置：`configs/semantic_planner_lora.yaml`

训练脚本：`scripts/81_train_semantic_planner_lora.sh`

结果：

- 240 iter；
- 验证损失 `2.472 → 0.029`；
- 基础模型任务正确率 `4/32 = 12.5%`；
- 任务 LoRA 正确率 `29/32 = 90.6%`；
- JSON 有效率均为 `32/32`。

评估脚本：`scripts/82_eval_semantic_planner_adapter.py`

## 独立服务

语义 Planner 使用独立 MLX 服务：

```text
LOCAL_LLM_SEMANTIC_PORT=8082
LOCAL_LLM_SEMANTIC_ADAPTER_PATH=data/models/qwen2.5-1.5b-semantic-planner-lora
```

润色服务保持基础模型，避免任务 LoRA 的 JSON 倾向污染自然表达。

## 运行开关

```bash
LOCAL_LLM_SEMANTIC_ANALYSIS=1
LOCAL_LLM_ACTION_RERANK=1
```

任一开关关闭，系统仍可完整运行并回退到规则 Planner。

## 回归结果

- 规则路径：`121/121`；
- 语义 LoRA 服务路径：`121/121`；
- 全库测试：`351` 项；
- 语义模型实际参与：10 个歧义回合；
- 所有模型输出都有安全、置信度和 JSON 回退。

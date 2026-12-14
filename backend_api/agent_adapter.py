"""Adaptive empathetic interview agent for elderly depression screening.

The agent is intentionally independent from any single LLM provider:

* without an API key it runs a local, topic-aware interviewer;
* with ``OPENAI_API_KEY`` (or an api_key in context) it uses the LLM to
  generate warmer replies and falls back to the local interviewer on error.

The interface remains compatible with the original ``AgentAdapter`` contract.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import wraps
from typing import Any

from elderly_depression.dialogue_understanding import (
    UtteranceAnalysis,
    analyze_utterance,
)
from elderly_depression.negation import has_any_unnegated_keyword
from elderly_depression.dialogue_planner import (
    ClinicalPlan,
    apply_action_selection,
    plan_clinical_action,
)
from elderly_depression.local_semantic_analyzer import (
    TurnSemantics,
    analyze_turn_semantics,
    rerank_planner_actions,
)
from elderly_depression.topic_decision import (
    TopicDecision,
    resolve_topic_decision,
)


SAFETY_WORDS = [
    "想死",
    "自杀",
    "不想活",
    "不想活了",
    "活不下去",
    "活着没意思",
    "活着没意义",
    "没有活下去的意义",
    "不如走了",
    "走了算了",
    "想一了百了",
    "结束生命",
    "伤害自己",
    "自残",
    "死了算了",
    "离开这个世界",
    "不想醒来",
    "希望睡过去",
    "消失就好了",
    "没有我更好",
    "活够了",
    "真的撑不住了",
    "快撑不住了",
    "想解脱",
]

BODY_PARTS = [
    "肩膀",
    "肩",
    "脖子",
    "颈椎",
    "腰",
    "背",
    "膝盖",
    "关节",
    "髋",
    "肚子",
    "胃",
    "胸口",
    "头",
    "手臂",
    "手指",
    "腿",
    "脚踝",
    "脚",
    "牙",
]

PHQ9_EVIDENCE_MAP = {
    "兴趣减退": [1],
    "情绪低落": [2],
    "睡眠差": [3],
    "躯体不适": [4, 5],
    "自责/负担": [6],
    "认知下降": [7],
    "自杀意念": [9],
    "无望感": [2, 6],
}

PHQ9_ITEM_LABELS = {
    1: "兴趣或愉悦感减退",
    2: "情绪低落、沮丧或绝望",
    3: "入睡困难、睡眠不安或睡眠过多",
    4: "疲倦或没有活力",
    5: "食欲不振或进食过多",
    6: "自责、失败感或让家人失望",
    7: "注意力难以集中",
    8: "动作或说话迟缓、烦躁不安",
    9: "自伤或死亡相关念头",
}

TOPIC_REFLECTIONS = {
    "sleep": [
        "睡眠变化确实会影响一整天的状态。",
        "睡不好会让人白天明显更累。",
        "睡眠这件事反复起来，确实挺折腾人。",
    ],
    "interest": [
        "以前喜欢的事变得不想做，会让人有些失落。",
        "这种提不起劲的变化，确实值得慢慢说说。",
        "听起来这些事现在做起来少了些乐趣。",
    ],
    "mood": [
        "这段时间心里不好受，确实不容易。",
        "情绪压在心里，人会很累。",
        "这种难受的感觉，慢慢说就好。",
    ],
    "somatic": [
        "身体不舒服会拖累心情和日常活动。",
        "长期不舒服确实会让人烦躁、没力气。",
        "身体上的难受和情绪常常会互相影响。",
    ],
    "cognition": [
        "记性和注意力变化会让人担心。",
        "这种变化如果持续，确实值得留意。",
        "记不住事情时，人容易着急，也会影响做事的信心。",
    ],
    "social": [
        "缺少说话的人，孤单感会很明显。",
        "一个人待久了，心里会空落落的。",
        "有人能说说话，对心情确实很重要。",
    ],
    "negative_cognition": [
        "这些想法听起来很沉重。",
        "把这样的感受说出来并不容易。",
        "这种自责和没盼头的感觉，确实会压得人很累。",
    ],
}

PROGRESS_QUESTIONS = {
    "sleep": "这种睡眠变化持续多久了，白天精神受影响吗？",
    "interest": "这种变化持续多久了，最近还愿意做哪些以前喜欢的事？",
    "mood": "这种感受大概持续多久了，有没有影响吃饭、睡眠或出门？",
    "somatic": "这个不舒服大概持续多久了，做什么事情时更明显？",
    "cognition": "这种记性或注意力变化，是最近才明显，还是已经持续一阵子？",
    "social": "最近一周，您和谁见过面或通过电话？",
    "negative_cognition": "这种想法最近大概多久出现一次？",
    "medication": "您更容易忘记哪一顿药，最近有没有头晕、心慌或皮疹？",
    "medical_history": "最近一次测量或复查是什么时候，结果大概怎么样？",
    "function": "现在最影响日常生活的，是洗澡、穿衣、做饭，还是走路？",
    "falls": "最近跌倒或差点跌倒是在什么场景，有没有受伤？",
    "diet": "最近体重有没有明显变化，持续多久了？",
    "sensory": "这个变化是慢慢出现还是突然出现，影响日常交流了吗？",
    "care_support": "遇到急事时，身边有能马上联系到的人吗？",
}

GENERIC_REFLECTIONS = [
    "我在听，您可以慢慢说。",
    "您可以继续说说，不用急着组织语言。",
    "嗯，我明白您的意思了。",
]

POSITIVE_REFLECTIONS = [
    "这些能让您舒服一点的事，很重要。",
    "听起来这些小事给了您一些力量。",
    "有这样的支撑，日子会好过一些。",
]


CUE_RULES: list[tuple[str, list[str]]] = [
    ("自杀意念", SAFETY_WORDS),
    ("近期丧偶", ["老伴去世", "老伴走了", "老伴走后", "配偶去世", "丧偶"]),
    ("无望感", ["没盼头", "绝望", "没希望", "没有出路", "熬不下去", "熬不住", "心里空", "空空的"]),
    ("自责/负担", ["拖累", "负担", "对不起", "累赘", "没用", "废物", "拖后腿", "不想麻烦", "自己扛", "连累", "照顾得不够好"]),
    ("睡眠差", ["失眠", "睡不着", "睡不好", "睡不够", "睡觉睡不够", "睡不醒", "睡眠不足", "没睡好", "睡得不太好", "半夜醒", "凌晨醒", "凌晨三点", "凌晨两点", "醒得早", "再睡很难", "醒三四次", "睡不踏实", "睡不了觉", "起夜", "上厕所三四次", "多梦", "没精神", "入睡难", "一个多小时", "才能睡着"]),
    ("兴趣减退", ["没意思", "没兴趣", "提不起兴趣", "什么都不想做", "什么都不想干", "不想做事", "不想干", "提不起劲", "不想动", "不想出门", "不爱说话", "没劲", "书法", "一次也不想写", "一点都不想去"]),
    ("情绪低落", ["难过", "伤心", "低落", "烦", "心里堵", "难受", "哭", "压抑", "开心不起来", "担心", "发慌", "脾气", "发火", "情绪一会儿"]),
    ("躯体不适", ["疼", "痛", "乏力", "没力气", "没有力气", "吃不下", "没胃口", "胃口不好", "胃口差", "头晕", "心慌", "胸闷", "身体不舒服", "肩膀", "肩", "脖子", "颈椎", "腰", "背", "膝盖", "关节", "髋", "肚子", "胃疼", "胃痛", "胃胀", "胃病", "胃不舒服", "胸口", "手臂", "手指", "腿", "脚踝", "脚", "牙"]),
    ("认知下降", ["记不住", "记性", "注意力", "脑子", "忘事", "忘钥匙", "忘记关火", "忘关火", "糊涂", "反应慢", "反应变慢", "找不到词", "算错账", "迷路", "反复问", "同一个问题", "重复问", "反应不过来"]),
    ("用药管理", ["吃药", "服药", "漏服", "忘记吃药", "吃没吃", "再吃一遍", "保健品", "不知道每种药", "药盒上的字", "吃错药"]),
    ("慢病管理", ["高血压", "血压", "糖尿病", "血糖", "低血糖", "帕金森", "慢阻肺", "心脏不好"]),
    ("视听变化", ["看不清", "听不清", "视力", "听力", "助听器", "接电话"]),
    ("跌倒风险", ["跌倒", "摔倒", "摔了一跤", "跌了一跤", "摔了两次", "摔了三次", "反复摔", "站不稳", "走路不稳", "怕摔", "地面滑", "门槛", "绊"]),
    ("社交孤立", ["孤独", "孤单", "没人说话", "没人陪", "不出门", "见不到人", "一个人", "很少回来", "不常回来", "冷清", "搬走", "只有电视", "子女都在外地", "谁也不想见", "没有能马上联系"]),
    ("保护因素", ["有人陪", "子女", "老伴", "朋友", "邻居", "散步", "活动", "有人说话", "医生", "吃药"]),
]


GREETING_WORDS = [
    "你好",
    "您好",
    "你好呀",
    "早上好",
    "下午好",
    "晚上好",
    "嗨",
    "在吗",
    "在不在",
    "hello",
    "hi",
]


COMPANION_FASTPATH_WORDS = [
    "开心",
    "高兴",
    "不错",
    "喜欢",
    "出去",
    "散步",
    "锻炼",
    "下棋",
    "听戏",
    "养花",
    "串门",
    "天气",
    "下雨",
    "下雪",
    "太阳",
    "热",
    "冷",
    "晴",
    "风",
    "吃",
    "饭",
    "菜",
    "胃口",
    "做饭",
    "早餐",
    "午饭",
    "晚饭",
    "孩子",
    "孙子",
    "老伴",
    "家人",
    "儿子",
    "女儿",
    "身体",
    "疼",
    "痛",
    "累",
    "不舒服",
    "病",
    "药",
    "难过",
    "伤心",
    "孤单",
    "孤独",
    "烦",
    "心情",
    "没意思",
    "不好",
    "不行",
    "难受",
    "糟糕",
    "没胃口",
    "吃不下",
    "睡不着",
]

ACUTE_ILLNESS_TERMS = [
    "感冒",
    "着凉",
    "发烧",
    "发热",
    "咳嗽",
    "鼻塞",
    "嗓子疼",
    "喉咙痛",
]

ACUTE_SLEEP_TERMS = [
    "睡",
    "睡眠",
    "夜里",
    "晚上",
]

RECOVERY_TERMS = [
    "好多了",
    "好一些",
    "好转",
    "缓解",
    "轻多了",
    "没事了",
    "恢复",
]

HOBBY_TERMS = [
    "健身",
    "锻炼",
    "下棋",
    "听戏",
    "唱歌",
    "跳舞",
    "广场舞",
    "太极",
    "散步",
    "养花",
    "画画",
    "书法",
    "钓鱼",
    "旅游",
]


TOPIC_MAP = {
    "sleep": [
        "睡眠",
        "睡不着",
        "睡不好",
        "睡不够",
        "睡觉睡不够",
        "睡不醒",
        "睡眠不足",
        "睡晚",
        "睡得晚",
        "睡得比较晚",
        "睡得很晚",
        "睡得挺晚",
        "睡得有点晚",
        "睡得偏晚",
        "晚睡",
        "熬夜",
        "熬到",
        "睡迟",
        "看晚了",
        "聊晚了",
        "半夜",
        "醒",
        "多梦",
        "做梦",
        "噩梦",
        "困",
        "没精神",
        "入睡",
        "失眠",
        "作息",
        "难调",
    ],
    "interest": ["没意思", "没兴趣", "提不起兴趣", "什么都不想做", "什么都不想干", "不想做事", "不想干", "提不起劲", "不想动", "不想出门", "爱好", "喜欢", "开心不起来", "没劲"],
    "mood": ["难过", "伤心", "低落", "烦", "心里堵", "难受", "哭", "压抑", "情绪", "心情"],
    "somatic": ["疼", "痛", "乏力", "没力气", "没有力气", "吃不下", "没胃口", "胃口", "头晕", "心慌", "胸闷", "身体", "累", "病", "肩膀", "肩", "脖子", "颈椎", "腰", "背", "膝盖", "关节", "髋", "肚子", "胃", "胸口", "手臂", "手指", "腿", "脚踝", "脚", "牙"],
    "cognition": ["记不住", "记性", "注意力", "脑子", "忘事", "糊涂", "反应慢", "想不起来"],
    "social": [
        "孤独",
        "孤单",
        "没人说话",
        "没人陪",
        "不出门",
        "朋友",
        "邻居",
        "家人",
        "子女",
        "孩子",
        "一个人",
        "没来看",
    ],
    "negative_cognition": ["没盼头", "绝望", "没希望", "拖累", "负担", "对不起", "没用", "累赘", "活着没意思", "没有出路", "心里空", "空空的"],
    "safety": SAFETY_WORDS,
}

PSYCHOSOCIAL_RELATION_SUBJECTS = [
    "男方",
    "女方",
    "男友",
    "女友",
    "丈夫",
    "妻子",
    "伴侣",
    "领导",
    "同事",
    "朋友",
    "父母",
    "母亲",
    "父亲",
    "妈",
    "爸",
    "妈妈",
    "爸爸",
    "孩子",
    "女儿",
    "儿子",
]

ANHEDONIA_PRIORITY_TERMS = [
    "什么都不想干",
    "什么都不想做",
    "什么都不愿意做",
    "提不起劲",
    "提不起兴趣",
    "对什么都没兴趣",
]

COGNITION_PRIORITY_TERMS = [
    "反应变慢",
    "反应慢",
    "找不到词",
    "算错账",
    "迷路",
    "忘钥匙",
    "忘事",
    "忘记关火",
    "忘关火",
    "反复问",
    "同一个问题",
    "重复问",
    "突然说话很糊涂",
    "反应不过来",
    "记不住",
    "注意力",
    "记性",
]

BODY_WEAKNESS_TERMS = [
    "没劲",
    "乏力",
    "无力",
    "没有力气",
]

SLEEP_PRIORITY_TERMS = [
    "睡不够",
    "睡觉睡不够",
    "睡不醒",
    "睡眠不足",
    "睡十个小时",
    "睡十个小时还是",
    "躺一个多小时才能睡着",
    "才能睡着",
    "晚上八点就睡",
    "凌晨两点又醒",
    "起夜",
    "上厕所三四次",
    "睡前总看手机",
    "没睡好",
]

MOOD_PRIORITY_TERMS = [
    "担心",
    "心慌",
    "发慌",
    "脾气特别大",
    "一点小事就发火",
    "情绪一会儿好",
]

NEGATIVE_COGNITION_PRIORITY_TERMS = [
    "没盼头",
    "心里空",
    "心里空空",
    "绝望",
    "没希望",
]

INTEREST_PRIORITY_TERMS = [
    "一次也不想写",
    "一点都不想去",
    "不想出去活动",
    "以前每天写书法",
]

SOCIAL_PRIORITY_TERMS = [
    "只有电视陪",
    "邻居搬走",
    "子女都在外地",
    "没有能马上联系的紧急联系人",
    "谁也不想见",
]

SOMATIC_PRIORITY_TERMS = [
    "手抖",
    "拿筷子都不稳",
    "弯腰穿袜子",
    "帕金森",
]

MEDICATION_PRIORITY_TERMS = [
    "忘了吃没吃",
    "吃没吃",
    "再吃一遍",
    "重复吃",
    "保健品",
    "不知道每种药",
]

PSYCHOSOCIAL_RELATION_CONTEXT = [
    "关系",
    "相处",
    "沟通",
    "表达",
    "不满",
    "指责",
    "控制",
    "边界",
    "复合",
    "态度",
    "期待",
    "吵架",
    "冲突",
    "怀疑",
    "敏感",
    "在意",
    "看别人",
    "关注别人",
    "隐瞒",
    "结婚",
    "背叛",
    "欺骗",
    "藕断丝连",
    "痛苦",
    "冷战",
    "分手",
    "互动",
    "对待",
    "暧昧",
    "引导",
    "管教",
    "教育",
    "无力",
    "不知道怎么办",
    "没劲",
    "价值",
    "不学习",
]

CAREGIVING_TRANSITION_TERMS = [
    "爷爷奶奶带",
    "老人带",
    "隔代",
    "不适应小家庭",
    "回到小家庭",
    "接回来",
]

CHILD_MEANINGLESSNESS_TERMS = [
    "孩子觉得生活没劲",
    "孩子觉得没意思",
    "孩子没动力",
    "孩子提不起劲",
    "孩子不想动",
    "孩子不想上学",
]

PROFESSIONAL_PARENT_TOPICS = {
    "medication": "somatic",
    "medical_history": "somatic",
    "function": "somatic",
    "falls": "somatic",
    "diet": "somatic",
    "sensory": "somatic",
    "care_support": "social",
}

PROFESSIONAL_CUE_MAP = {
    "medication": "用药管理",
    "medical_history": "慢病管理",
    "function": "日常功能变化",
    "falls": "跌倒风险",
    "diet": "饮食变化",
    "sensory": "视听变化",
    "care_support": "照护支持",
}

ADDRESSED_ISSUE_LABELS = {
    "sleep_rhythm": "睡眠作息",
    "sleep_maintenance": "夜间反复醒",
    "sleep_early": "早醒",
    "sleep_onset": "入睡困难",
    "sleep_daytime": "白天困倦",
    "sleep_quality": "夜间睡眠质量",
    "sleep_impact": "睡眠对白天的影响",
    "medication": "用药管理",
    "medical_history": "慢病管理",
    "function": "日常功能",
    "falls": "跌倒风险",
    "diet": "饮食与体重",
    "sensory": "视力与听力",
    "care_support": "照护支持",
}

PROFESSIONAL_FOLLOWUP_KEYWORDS = {
    "medication": [
        "早上",
        "中午",
        "晚上",
        "睡前",
        "两顿",
        "都忘",
        "记不住",
        "不确定",
    ],
    "medical_history": [
        "高",
        "低",
        "正常",
        "没测",
        "没有测",
        "不知道",
        "复诊",
        "医生",
    ],
    "function": ["洗澡", "穿衣", "上厕所", "做饭", "走路", "都需要", "还能"],
    "falls": ["起床", "洗澡", "走路", "转身", "都有", "偶尔", "经常"],
    "diet": ["斤", "公斤", "千克", "天", "周", "月", "不知道", "没称"],
    "sensory": ["逐渐", "慢慢", "突然", "一边", "两边", "一只", "两只"],
    "care_support": ["能", "不能", "有人", "没人", "电话", "号码", "独居"],
}

PROFESSIONAL_FOLLOWUP_CLOSERS = {
    "medication": (
        "容易忘的那一顿可以单独放一板药或设一个固定提醒。"
        "如果连续漏服，先联系医生确认，不要自行加倍。"
    ),
    "medication_side_effect": (
        "请把不适出现的时间、持续多久和当时服用的药记下来。"
        "如果头晕加重、晕倒或心慌明显，先联系医生或及时就医。"
    ),
    "medical_history": (
        "把数值和测量时间记在同一个本子上，复诊时按时间顺序给医生看。"
        "如果数值明显异常并伴随胸闷、头晕等不适，要及时就医。"
    ),
    "function": (
        "最费力的动作可以拆小来做，洗澡和起身时先保证旁边有扶手或家人在场。"
    ),
    "falls": (
        "先处理地面障碍、照明和拖鞋防滑。起身、转身慢一点，"
        "近期反复不稳时尽量让人陪同。"
    ),
    "diet": (
        "先少量多餐并保证饮水，记录体重变化。持续下降或伴吞咽困难时要尽快就医。"
    ),
    "sensory": (
        "如果是逐渐变化，可以安排视力或听力检查；突然变化要尽快就医。"
    ),
    "care_support": (
        "把紧急联系人、常用药和就医信息放在固定位置，遇到急事会更快得到帮助。"
    ),
}

CORE_FOLLOWUP_CLOSERS = {
    "sleep": "这些睡眠细节我已经记下，可以和后面的量表结果一起看。",
    "interest": "能说出具体场景，有助于区分短暂没劲和持续的兴趣减退。",
    "mood": "这些情绪细节有助于判断持续时间和影响程度。",
    "somatic": "把部位、时间和诱因记下来，之后给医生看会更清楚。",
    "cognition": "这种具体变化比笼统地说记性差更有参考价值。",
    "social": "家人愿意常来是重要的支持，可以留意见面后心情是否轻松一点。",
    "negative_cognition": "出现这些想法时，有一个能信任的人可以说一说很重要。",
}

STRONG_CARE_RESPONSES = {
    "mood": (
        "听到您最近经常被这些情绪困住，我有些担心。"
        "这不是您太脆弱，一个人扛着会很累。"
        "您愿意的话，可以先联系一位信任的家人、朋友或医生，让对方知道您最近的状态；"
        "如果低落已经持续两周以上，或影响了吃饭、睡眠和日常活动，建议尽快做专业评估。"
        "这种状态有没有影响吃饭、睡觉、出门或日常事务？"
    ),
    "cognition": (
        "经常记不住或集中不了注意力，确实会让人着急，也会打击做事的信心。"
        "先不要责怪自己，您愿意的话，可以把钥匙、药和电话放在固定位置，并让家人知道最近的变化。"
        "如果变化突然加重或已经影响日常生活，建议尽快做专业评估。"
        "现在最影响您的是忘事、找不到东西，还是注意力难以集中？"
    ),
    "negative_cognition": (
        "听到您这样看自己，我很担心。"
        "这种自责和没盼头的感觉会把人压得很累，但不是您的错，也不需要一个人扛。"
        "您愿意的话，请先告诉一位信任的家人、朋友或医生，让对方陪您一会儿；"
        "如果出现伤害自己的想法，请立即联系家人并拨打 120、110 或心理援助热线 12356。"
        "您现在安全吗，身边有没有能马上联系到的人？"
    ),
}

AFFIRMATIVE_SHORT_ANSWERS = {
    "愿意",
    "愿意的",
    "愿意啊",
    "当然愿意",
    "是的",
    "是",
    "对",
    "对的",
    "会的",
    "会",
    "有的",
    "有",
    "能",
    "可以",
    "嗯",
    "好",
    "好的",
}

NEGATIVE_SHORT_ANSWERS = {
    "不愿意",
    "不想",
    "不想做",
    "不会",
    "不会的",
    "没有",
    "没",
    "不能",
    "不可以",
    "不是",
    "否",
}

PARTIAL_AFFIRMATIVE_SHORT_ANSWERS = {
    "偶尔会",
    "有时候会",
    "有时会",
    "会一点",
    "有一点",
    "有点",
    "偶尔",
    "有时候",
    "有时",
    "偶尔有",
    "偶尔出现",
}

POSITIVE_SHORT_ANSWERS = {
    "还可以",
    "还行",
    "还好",
    "挺好",
    "挺不错",
    "不错",
    "很好",
    "睡得好",
    "睡得挺好",
    "睡眠不错",
    "白天也还好",
    "白天还行",
}

POSITIVE_TOPIC_PATTERNS = {
    "sleep": [
        r"(?:最近|这阵子|最近一周|目前|现在)?(?:睡眠|睡觉|入睡|晚上)(?:还|也|基本|总体)?(?:可以|行|不错|正常|稳定)(?:吧|呀|呢)?",
        r"(?:最近|这阵子|目前|现在)?(?:睡|精神)(?:得|还|也|基本|总体)?(?:可以|行|不错|正常)(?:吧|呀|呢)?",
    ],
    "mood": [
        r"(?:最近|这阵子|目前|现在)?(?:心情|情绪)(?:还|也|基本|总体)?(?:可以|行|好|不错|平稳|稳定)(?:吧|呀|呢)?",
    ],
    "somatic": [
        r"(?:最近|这阵子|目前|现在)?(?:身体|身上)(?:还|也|基本|总体)?(?:可以|行|不错|正常|稳定)(?:吧|呀|呢)?",
        r"(?:最近|这阵子|目前|现在)?胃口(?:还|也|基本|总体)?(?:可以|行|不错|正常|稳定)(?:吧|呀|呢)?",
    ],
    "cognition": [
        r"(?:最近|这阵子|目前|现在)?(?:记性|记忆力|注意力)(?:还|也|基本|总体)?(?:可以|行|不错|正常)(?:吧|呀|呢)?",
    ],
    "interest": [
        r"(?:最近|这阵子|目前|现在)?(?:兴趣|劲头)(?:还|也|基本|总体)?(?:可以|行|不错|有|在|保持)(?:吧|呀|呢)?",
    ],
    "social": [
        r"(?:最近|这阵子|目前|现在)?(?:社交|和人相处|和人来往)(?:还|也|基本|总体)?(?:可以|行|不错|正常)(?:吧|呀|呢)?",
    ],
    "negative_cognition": [
        r"(?:最近|这阵子|目前|现在)?(?:没有|没)(?:觉得)?(?:自己)?(?:成了)?(?:负担|累赘|没盼头)(?:吧|呀|呢)?",
        r"(?:最近|这阵子|目前|现在)?(?:不觉得|没觉得)(?:生活没盼头|自己成了负担|自己是负担)(?:吧|呀|呢)?",
    ],
}

GENERAL_POSITIVE_ANSWERS = [
    r"(?:最近|这阵子|目前|现在)?(?:都|总体|整体)(?:还|也)?(?:好|可以|行|不错)(?:吧|呀|呢)?",
    r"(?:最近|这阵子|目前|现在)?(?:基本|大致)(?:没问题|还好|稳定|正常)(?:吧|呀|呢)?",
    r"(?:最近|这阵子|目前|现在)?(?:没什么|没有)(?:明显)?(?:问题|困扰)(?:吧|呀|呢)?",
]

POSITIVE_ANSWER_NEGATIVE_MARKERS = [
    "不好",
    "不太",
    "难受",
    "低落",
    "睡不着",
    "睡不好",
    "失眠",
    "疼",
    "痛",
    "不舒服",
    "没力气",
    "记不住",
    "孤单",
    "孤独",
    "没盼头",
    "负担",
]

UNCERTAIN_SHORT_ANSWERS = {
    "还行吧",
    "一般",
    "说不清",
    "说不清楚",
    "不知道",
    "不确定",
    "不好说",
    "可能吧",
}

EXPLICIT_CORRECTION_PHRASES = [
    "不是这个意思",
    "我不是这个意思",
    "我没这么说",
    "我没有这么说",
    "你理解错了",
    "你误会了",
    "听错了",
]

BOT_DISSATISFACTION_PHRASES = [
    "太机械",
    "太人机",
    "像机器人",
    "答非所问",
    "你听不懂",
    "你没听懂",
    "太啰嗦",
    "别问了",
    "不要一直问",
    "不想回答",
    "不想说这个",
    "换个话题",
]

ASSUMPTION_TERMS = [
    "乐趣",
    "兴趣",
    "没意思",
    "难受",
    "孤单",
    "孤独",
    "睡不好",
    "失眠",
    "疼痛",
    "不舒服",
    "忘记吃药",
    "记不住",
]

DIAGNOSIS_REQUEST_PATTERNS = [
    "我是不是得了",
    "是不是抑郁症",
    "是不是痴呆",
    "确诊一下",
    "直接告诉我是",
]

MEDICATION_CHANGE_PATTERNS = [
    "停药",
    "换药",
    "加量",
    "减量",
    "不想吃药",
    "不想继续吃药",
    "药不吃了",
    "把药停了",
    "自行停药",
    "不用看医生",
    "不用去医院",
    "直接吃什么药",
    "吃什么药能好",
]

HELP_REQUEST_PATTERNS = [
    "帮帮我",
    "我该怎么办",
    "不知道怎么办",
    "该怎么处理",
    "怎么做才好",
    "我需要帮助",
    "救命",
]

GENERAL_QUESTION_PATTERNS = [
    "为什么",
    "是不是",
    "如何",
    "怎么",
    "怎样",
    "能不能",
    "可不可以",
    "是否",
    "该不该",
    "会不会",
    "要不要",
    "有没有办法",
    "有办法",
    "是什么",
    "什么心理",
    "什么区别",
    "如何理解",
    "怎么理解",
    "怎么去理解",
    "怎样理解",
    "怎样去理解",
    "如何看待",
    "是什么心理",
    "怎么改",
    "如何调整",
    "如何引导",
    "怎么引导",
    "如何确定",
    "怎么确定",
    "如何放下",
    "怎么放下",
    "如何看开",
    "怎么想开",
    "咋办",
    "怎么办",
]

THIRD_PARTY_RISK_PERSONS = [
    "孩子",
    "女儿",
    "儿子",
    "妈妈",
    "爸爸",
    "母亲",
    "父亲",
    "老伴",
    "家人",
    "朋友",
    "同学",
    "学生",
    "男友",
    "女友",
    "妻子",
    "丈夫",
    "男孩",
    "女孩",
    "弟弟",
    "妹妹",
    "哥哥",
    "姐姐",
]

THIRD_PARTY_SAFETY_TERMS = [
    "自杀",
    "想死",
    "不想活",
    "活不下去",
    "伤害自己",
    "自残",
    "结束生命",
    "杀人",
    "伤害家人",
    "伤害了家人",
    "暴力倾向",
    "让父母去死",
]


@dataclass
class Topic:
    key: str
    label: str
    opening: str
    followups: list[str]


TOPICS: list[Topic] = [
    Topic(
        "sleep",
        "睡眠与精力",
        "最近这一周，您晚上睡得好吗？会不会半夜醒、醒得早，或者白天总没精神？",
        [
            "是入睡困难，还是半夜容易醒、醒得早？",
            "如果没睡好，第二天身体和精神会感觉怎么样？",
        ],
    ),
    Topic(
        "interest",
        "兴趣与愉悦",
        "以前让您高兴的事，比如下棋、听戏、养花、串门，现在还愿意做吗？",
        [
            "最近一次做喜欢的事，感觉还和以前一样开心吗？",
            "有没有因为提不起兴趣，就不太愿意出门或见人？",
        ],
    ),
    Topic(
        "mood",
        "情绪与感受",
        "最近是不是经常觉得心里堵、难过，或者会莫名其妙想掉眼泪？",
        [
            "这种难受的感觉，大概一天里会出现多久？",
            "有没有什么时候会觉得稍微轻松一点？",
        ],
    ),
    Topic(
        "somatic",
        "身体与共病",
        "最近身体上有没有疼痛、乏力或胃口不好，这些有没有反过来影响心情？",
        [
            "哪个地方最不舒服，持续多久了？",
            "这些不舒服有没有让您更难出门、睡觉或者做事情？",
        ],
    ),
    Topic(
        "cognition",
        "认知与注意",
        "最近记事情、集中注意力，会不会觉得比以前吃力？",
        [
            "这种记性变差或注意力不集中的情况，是最近几天才明显，还是已经持续一阵子了？",
            "这些记忆或注意力变化，对您平时做事情有没有造成困扰？",
        ],
    ),
    Topic(
        "social",
        "社交与孤独",
        "平时有人跟您说说话吗？会不会觉得孤单，或者没人真正理解自己？",
        [
            "最近一周，有没有跟家人、朋友或邻居见面或通电话？",
            "遇到烦心事的时候，身边有没有能说上话的人？",
        ],
    ),
    Topic(
        "negative_cognition",
        "无望与自责",
        "会不会觉得生活没什么盼头，或者觉得自己成了家里人的负担？",
        [
            "这种想法是偶尔有，还是最近经常出现？",
            "最难受的时候，您通常会怎么熬过去？",
        ],
    ),
]

VALID_TOPIC_KEYS = {topic.key for topic in TOPICS}
CORE_CLINICAL_TOPICS = [
    "mood",
    "interest",
    "sleep",
    "somatic",
    "cognition",
    "social",
    "negative_cognition",
]


def build_clinical_agenda(context: dict[str, Any] | None = None) -> list[str]:
    """Order interview topics from measured risk and baseline vulnerability."""

    context = context or {}
    if not any(
        context.get(key) not in (None, "")
        for key in [
            "age",
            "married",
            "comorbidity_count",
            "sleep_quality",
            "self_rated_health",
            "scale_level",
            "focus_topic",
        ]
    ):
        return [topic.key for topic in TOPICS]
    priority: list[str] = []
    focus_topic = str(context.get("focus_topic") or "")
    scale_level = str(context.get("scale_level") or "")
    try:
        sleep_quality = int(context.get("sleep_quality") or 0)
    except (TypeError, ValueError):
        sleep_quality = 0
    try:
        comorbidity_count = int(context.get("comorbidity_count") or 0)
    except (TypeError, ValueError):
        comorbidity_count = 0
    try:
        self_rated_health = int(context.get("self_rated_health") or 0)
    except (TypeError, ValueError):
        self_rated_health = 0
    try:
        age = int(context.get("age") or 0)
    except (TypeError, ValueError):
        age = 0
    married = context.get("married")

    if scale_level in {"moderately_severe", "severe"}:
        priority.append("negative_cognition")
    if focus_topic in VALID_TOPIC_KEYS:
        priority.append(focus_topic)
    if focus_topic == "mood":
        priority.append("interest")
    elif focus_topic == "interest":
        priority.append("mood")
    if sleep_quality >= 4:
        priority.append("sleep")
    if comorbidity_count >= 3 or self_rated_health >= 4:
        priority.extend(["somatic", "mood"])
    if married is False or age >= 80:
        priority.append("social")

    ordered: list[str] = []
    for topic in priority + CORE_CLINICAL_TOPICS:
        if topic in VALID_TOPIC_KEYS and topic not in ordered:
            ordered.append(topic)
    return ordered


INTENT_FASTPATH_THRESHOLD = 0.55
TOPIC_PRIORITY = [
    "safety",
    "negative_cognition",
    "cognition",
    "sleep",
    "interest",
    "mood",
    "social",
    "somatic",
]
PROFESSIONAL_KEYWORDS = {
    "falls": [
        "跌倒",
        "摔倒",
        "摔了一跤",
        "跌了一跤",
        "摔了两次",
        "反复摔",
        "怕摔",
        "地面滑",
        "门槛",
        "绊我",
        "绊脚",
        "站不稳",
        "走路不稳",
    ],
    "medication": ["吃药", "服药", "漏服", "停药", "药效", "药", "忘记吃"],
    "medical_history": [
        "高血压",
        "血压高",
        "血压不稳",
        "担心血压",
        "糖尿病",
        "血糖高",
        "血糖不稳",
        "担心血糖",
        "心脏病",
        "心脏不好",
        "走几步就喘",
        "活动后喘",
        "气喘",
        "复诊",
        "住院",
    ],
    "function": ["洗澡", "穿衣", "做饭", "上楼", "走路费劲", "弯腰穿袜子", "穿袜子", "弯腰困难"],
    "diet": ["体重下降", "体重减轻", "胃口", "吃不下", "吃得少"],
    "sensory": [
        "听力",
        "视力",
        "看不清",
        "看东西不清楚",
        "听不清",
        "听东西不清楚",
        "听不见",
        "耳鸣",
        "看东西模糊",
        "视物模糊",
        "视力模糊",
        "配眼镜",
        "眼睛看不清",
        "接电话",
        "电话听不清",
        "助听器",
    ],
    "care_support": ["照顾", "护工", "独居", "一个人住", "需要人帮"],
}
COMPANION_KEYWORDS = {
    "greeting": ["你好", "您好", "在吗", "好久不见", "刚坐下"],
    "weather": ["天气", "下雨", "下雪", "太阳", "风", "热", "冷", "晴"],
    "food": ["吃", "饭", "菜", "饺子", "粥", "胃口", "做饭", "面条"],
    "family": ["孩子", "儿子", "女儿", "孙子", "老伴", "家人"],
    "hobby": ["下棋", "听戏", "养花", "散步", "锻炼", "爱好"],
    "health": ["身体", "腿", "疼", "累", "没力气", "没有力气", "精神", "睡得", "作息", "肩膀", "肩", "脖子", "颈椎", "腰", "背", "膝盖", "关节", "髋", "肚子", "胃", "胸口", "头", "手臂", "手指", "脚踝", "脚", "牙"],
    "memory": ["以前", "年轻", "小时候", "想起", "老房子"],
    "life_review": ["一辈子", "人生", "这一生", "最骄傲", "成就", "遗憾", "当年"],
    "dignity": ["没用", "废物", "负担", "累赘", "不中用", "没有价值", "不如以前"],
    "negative_event": ["烦", "难受", "委屈", "不开心", "心情不好"],
    "positive_event": ["开心", "高兴", "好事", "来看我", "打电话", "收到"],
    "loneliness": ["孤单", "孤独", "一个人", "没人说话", "冷清"],
    "festival": ["过节", "春节", "中秋", "端午", "年货", "团聚"],
    "pet": ["猫", "狗", "小鸟", "宠物"],
    "media": ["电视", "新闻", "电影", "听歌", "老歌"],
    "neighbor": ["邻居", "楼下", "小区", "串门"],
    "farewell": ["先聊到", "下次再聊", "谢谢你陪", "去休息", "再见"],
}


SAFETY_REPLY = (
    "听到您这样说，我很担心。您现在的安全最重要。"
    "如果有伤害自己的想法，请先不要一个人扛着，马上告诉身边可信的家人或医生；"
    "紧急时请拨打当地精神卫生热线或急救电话。我在这里陪您，但无法替代专业急救。"
    "请先告诉我：您现在安全吗，身边有没有能马上联系到的人，并能陪着您？"
)

CLOSING = (
    "谢谢您今天跟我聊了这么多。听起来您在睡眠、情绪和身体感受上都有一些负担，"
    "这些信息我会整理成风险线索。您最希望先解决、或者最让您放心不下的是哪一件事？"
)

COMPANION_GREETING = (
    "您好呀，今天过得怎么样？"
    "咱们可以随便聊聊，说说天气、家里的事、吃的饭，或者心里想说的话。"
)

COMPANION_SAFETY_REPLY = (
    "听到您这样说，我很担心。您对我来说很重要，安全最要紧。"
    "如果有伤害自己的想法，请先告诉身边可信的家人或医生，紧急时拨打当地精神卫生热线。"
    "我会继续在这里陪着您。请先告诉我：您现在安全吗，身边有没有能马上联系到的人，并能陪着您？"
)


@dataclass
class InterviewState:
    covered: set[str] = field(default_factory=set)
    skipped_topics: set[str] = field(default_factory=set)
    current_topic: str = "sleep"
    attempts: dict[str, int] = field(default_factory=dict)
    risk_cues: list[str] = field(default_factory=list)
    cue_confidence: dict[str, float] = field(default_factory=dict)
    safety_flagged: bool = False
    last_reply: str = ""
    llm_next_question: str = ""
    user_facts: dict[str, str] = field(default_factory=dict)
    memory_summary: str = ""
    turn_count: int = 0
    clinical_alert: dict | None = None
    pending_topic: str | None = None
    pending_slot: str | None = None
    topic_decision: dict[str, object] = field(default_factory=dict)
    semantic_analysis: dict[str, object] = field(default_factory=dict)
    clinical_plan: dict[str, object] = field(default_factory=dict)
    last_focus_text: str = ""
    last_focus_reason: str = ""
    last_positive_context: str = ""
    previous_focus_text: str = ""
    previous_topic: str = ""
    addressed_issues: set[str] = field(default_factory=set)
    suggested_topics: set[str] = field(default_factory=set)
    protective_factors: list[str] = field(default_factory=list)
    alliance_repair_count: int = 0
    last_alliance_repair: str = ""
    accepted_actions: list[str] = field(default_factory=list)
    last_guidance_ids: list[str] = field(default_factory=list)
    last_guidance_titles: list[str] = field(default_factory=list)
    last_guidance_prompt: str = ""
    safety_plan_status: str = ""
    clinical_findings: dict[str, str] = field(default_factory=dict)
    clinical_summary: str = ""
    support_preference: str = ""
    support_preference_topic: str = ""
    general_medical_id: str = ""
    general_medical_title: str = ""
    general_medical_question: str = ""
    medical_kb_sources: list[dict] = field(default_factory=list)
    medical_kb_prompt: str = ""
    negative_streak: int = 0
    negative_topics: list[str] = field(default_factory=list)
    asked_questions: list[str] = field(default_factory=list)
    last_user_signature: str = ""
    last_user_text: str = ""
    last_route: str = ""
    assessment_context: dict[str, Any] = field(default_factory=dict)
    clinical_agenda: list[str] = field(default_factory=list)


CHINESE_CLOCK_NUMBERS = {
    "零": 0,
    "一": 1,
    "两": 2,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
    "十一": 11,
    "十二": 12,
}

SLEEP_EXERCISE_PENDING_SLOTS = {
    "sleep_exercise_timing",
    "sleep_exercise_bedtime",
    "sleep_exercise_plan_choice",
}


def _parse_clock_times(text: str) -> list[int]:
    values = []
    for match in re.finditer(
        r"(?<!\d)([01]?\d|2[0-3])[:：]([0-5]\d)(?!\d)",
        text,
    ):
        values.append(int(match.group(1)))
    for match in re.finditer(r"([0-9]{1,2}|[零一二两三四五六七八九十]{1,3})点", text):
        token = match.group(1)
        if token.isdigit():
            value = int(token)
        elif token in CHINESE_CLOCK_NUMBERS:
            value = CHINESE_CLOCK_NUMBERS[token]
        elif token.startswith("十"):
            value = 10 + CHINESE_CLOCK_NUMBERS.get(token[-1], 0)
        else:
            value = CHINESE_CLOCK_NUMBERS.get(token[0], 0)
        if 0 <= value <= 23:
            values.append(value)
    return values


def _normalise_evening_hour(hour: int) -> int:
    """Map an exercise or bedtime hour to a comparable evening clock time."""
    if hour == 12:
        return 0
    if 1 <= hour <= 11:
        return hour + 12
    return hour


def _normalise_bedtime_hour(hour: int, text: str = "") -> int:
    """Infer bedtime from clock context without forcing 1 a.m. to 13:00."""

    compact = re.sub(r"\s+", "", text or "")
    if any(term in compact for term in ["凌晨", "半夜", "深夜", "夜里"]):
        return 0 if hour == 12 else hour
    if hour == 12:
        return 0
    if 1 <= hour <= 5:
        return hour
    if 6 <= hour <= 11:
        return hour + 12
    return hour


def _format_clock_hour(hour: int) -> str:
    return f"{hour % 24}点"


def _short_answer_polarity(text: str) -> str | None:
    raw = re.sub(r"[\s，,。！!？?]", "", str(text or ""))
    if raw in UNCERTAIN_SHORT_ANSWERS:
        return "uncertain"
    compact = raw
    compact = compact.replace("呢", "").replace("吧", "").replace("呀", "")
    positive_compact = compact[1:] if compact.startswith("也") else compact
    if positive_compact in POSITIVE_SHORT_ANSWERS:
        return "positive"
    if compact in NEGATIVE_SHORT_ANSWERS:
        return "negative"
    if compact in AFFIRMATIVE_SHORT_ANSWERS:
        return "affirmative"
    if compact in PARTIAL_AFFIRMATIVE_SHORT_ANSWERS:
        return "partial"
    if compact in UNCERTAIN_SHORT_ANSWERS:
        return "uncertain"
    if _positive_topic_answer(text) or any(
        re.fullmatch(pattern, compact)
        for pattern in GENERAL_POSITIVE_ANSWERS
    ):
        return "positive"
    return None


def _positive_topic_answer(
    text: str,
    fallback_topic: str | None = None,
) -> str | None:
    compact = re.sub(r"[\s，,。！!？?、；;]", "", str(text or ""))
    if any(marker in compact for marker in POSITIVE_ANSWER_NEGATIVE_MARKERS):
        return None
    for topic, patterns in POSITIVE_TOPIC_PATTERNS.items():
        if any(re.fullmatch(pattern, compact) for pattern in patterns):
            return topic
    if any(re.fullmatch(pattern, compact) for pattern in GENERAL_POSITIVE_ANSWERS):
        return fallback_topic
    return None


def _has_positive_sleep_statement(text: str) -> bool:
    compact = re.sub(r"[\s，,。！!？?、；;]", "", str(text or ""))
    return bool(
        re.search(
            r"(?:睡(?:得|的)|睡觉|睡眠)(?:也|还|都|也还|还算|基本|很|非常|挺)?"
            r"(?:不错|可以|还行|还好|挺好|好|稳定|稳|香|踏实|正常)",
            compact,
        )
    )


def _has_positive_daytime_statement(text: str) -> bool:
    compact = re.sub(r"[\s，,。！!？?、；;]", "", str(text or ""))
    return bool(
        re.search(
            r"(?:白天精神|白天状态|精神状态|精神头|白天|精力|精神)"
            r"(?:也|还|都|也还|还算|基本|很|非常|挺)?"
            r"(?:不错|可以|还行|还好|挺好|好|有精神|充沛|充足)",
            compact,
        )
    )


def _topic_from_question(question: str) -> str | None:
    compact = re.sub(r"\s+", "", question or "")
    if any(
        marker in compact
        for marker in ["负担", "累赘", "没盼头", "自责", "没用"]
    ):
        return "negative_cognition"
    if any(
        marker in compact
        for marker in ["情绪", "心里堵", "难受", "低落", "掉眼泪"]
    ):
        return "mood"
    if any(
        marker in compact
        for marker in ["记性", "注意力", "忘事", "记不住"]
    ):
        return "cognition"
    if any(
        marker in compact
        for marker in ["睡眠", "睡觉", "入睡", "夜里", "白天精神", "睡得好"]
    ):
        return "sleep"
    if any(
        marker in compact
        for marker in ["兴趣", "喜欢的事", "愿意做"]
    ):
        return "interest"
    if any(
        marker in compact
        for marker in ["见面", "通电话", "有人说话", "孤单", "没人理解"]
    ):
        return "social"
    if any(
        marker in compact
        for marker in ["身体", "疼痛", "乏力", "胃口", "不舒服"]
    ):
        return "somatic"
    return None


def _normalise_for_repetition(text: str) -> str:
    return re.sub(r"[\s，,。！!？?、；;：:\"'“”‘’（）()]", "", text or "")


def _has_priority_anhedonia(text: str) -> bool:
    compact = re.sub(r"\s+", "", str(text or ""))
    for term in ANHEDONIA_PRIORITY_TERMS:
        for match in re.finditer(re.escape(term), compact):
            prefix = compact[max(0, match.start() - 4) : match.start()]
            if not any(marker in prefix for marker in ["不是", "并非", "没有", "不再"]):
                return True
    return False


def _promote_topic(found: list[str], topic: str) -> None:
    if topic in found:
        found.remove(topic)
    insertion = 1 if found and found[0] == "safety" else 0
    found.insert(insertion, topic)


def _extract_questions(reply: str) -> list[str]:
    questions = []
    for part in re.split(r"(?<=[。！!？?])", reply or ""):
        part = part.strip()
        if part.endswith(("？", "?")):
            normalized = _normalise_for_repetition(part)
            if normalized:
                questions.append(normalized)
    return questions


def _priority_psychosocial_reply(
    context_text: str,
    is_continuation: bool,
) -> str | None:
    compact = re.sub(r"\s+", "", str(context_text or ""))
    partner_terms = [
        "男友",
        "女友",
        "男朋友",
        "女朋友",
        "丈夫",
        "妻子",
        "老公",
        "老婆",
        "伴侣",
        "对象",
        "前度",
        "前任",
        "渣男",
        "渣女",
    ]
    has_partner = any(term in compact for term in partner_terms)
    burden_terms = [
        "不想麻烦子女",
        "不想麻烦孩子",
        "什么都自己扛",
        "自己一个人扛",
        "怕连累家人",
    ]
    if any(term in compact for term in burden_terms):
        return (
            "听起来您习惯把困难自己扛着，怕开口后给子女添麻烦。"
            "长期这样会让身体和情绪都更累，也可能让别人误以为您不需要帮助。"
            "可以从一件最小、最具体的事情开始，比如请家人陪同复诊、代买一次药，"
            "或者每天固定通一次电话，不必一次把全部难处说出来。"
            "您最担心开口后子女会怎么反应？"
        )
    if any(term in compact for term in ["累赘", "拖累家里人", "家里的负担"]):
        return (
            "听到您把自己说成累赘或拖累，我能理解这种自责有多沉重。"
            "需要家人帮助不等于失去价值，也不代表您成了负担。"
            "可以先挑一位最信任的家人，只说“我最近总觉得自己拖累你们，想请你陪我聊聊”。"
            "这种想法最近多久出现一次？"
        )
    if any(
        term in compact
        for term in ["情绪一会儿好", "情绪一会好", "一会儿特别差"]
    ):
        return (
            "情绪一会儿好、一会儿又特别差，会让人很难安排生活，也会更耗神。"
            "可以先连续一周记录每天的情绪高低、睡眠和当时发生的事，"
            "看看波动是和具体事件有关，还是几乎每天都出现。"
            "这种情绪波动大概持续多久了？"
        )
    if any(
        term in compact
        for term in ["叫我出去活动", "叫我出去走走", "一点都不想去"]
    ):
        return (
            "邻居来邀请，您却一点都不想出去，这种连参与活动都没有力气的感觉值得留意。"
            "先不用勉强自己全程参加，可以先在门口坐几分钟或只和邻居说几句话。"
            "您更主要是提不起兴趣，还是腿脚、听力或体力不方便？"
        )
    if any(
        term in compact
        for term in ["反复问同一个问题", "重复问同一个问题", "反复问家人"]
    ):
        return (
            "反复问同一个问题会让家人担心，也可能是记忆、注意力或情绪焦虑造成的。"
            "先把问题内容、一天重复次数和是否忘记刚才问过记下来，"
            "并留意有没有忘记关火、吃错药或出门迷路。"
            "这种情况大概持续多久了，家人有没有发现明显变化？"
        )
    caregiver_collapse_terms = [
        "怕自己倒下",
        "自己哪天倒下",
        "我倒下",
        "没人照顾老伴",
        "老伴没人管",
    ]
    if any(term in compact for term in caregiver_collapse_terms):
        return (
            "听起来您把老伴的照护全压在自己身上，也担心自己一旦生病，家里就没有人接手。"
            "这不是想太多，长期照护者确实需要备用方案和休息。"
            "可以先列出至少两位紧急联系人，和家人、社区或医生商量临时替班，"
            "并把老伴的用药、饮食和就医信息写成一张交接单。"
            "目前有谁能在紧急时暂时接手？"
        )
    bereavement_terms = [
        "老伴去世",
        "老伴走了",
        "老伴走后",
        "老伴没了",
        "配偶去世",
        "丧偶",
    ]
    has_bereavement = any(term in compact for term in bereavement_terms)
    if has_bereavement and any(
        term in compact for term in ["照顾得不够好", "没照顾好", "都是我的错"]
    ):
        return (
            "听起来您不只承受着失去老伴的哀伤，还在反复责怪自己以前照顾得不够好。"
            "亲人离开后出现自责很常见，但照顾结果不能简单归成一个人的责任，"
            "也不能因此证明您做得不够。"
            "可以先和家人或专业人员把当时的照护经过慢慢梳理，不必一个人反复承受。"
            "这种自责通常在什么时候最强烈？"
        )
    if has_bereavement:
        return (
            "听到老伴离开的消息，我心里一沉。失去一起生活多年的伴侣后，"
            "反复想念、睡不好或提不起精神都很常见，哀伤本身不是“矫情”或软弱。"
            "先尽量让一位家人或朋友每天和您联系，吃饭、用药和睡眠不要长时间没人留意；"
            "如果这种状态持续两周以上，已经明显影响日常生活，或出现伤害自己的念头，请尽快找专业人员评估。"
            "老伴离开多久了，最近睡眠和吃饭受影响吗？"
        )

    fraud_terms = [
        "被骗",
        "骗了",
        "诈骗",
        "卷走",
        "转走",
        "钱被",
        "欠款",
        "几十万",
        "多万",
    ]
    betrayal_terms = [
        "渣男",
        "渣女",
        "前度",
        "前任",
        "出轨",
        "背叛",
        "劈腿",
        "骗感情",
        "隐瞒婚姻",
    ]
    if any(term in compact for term in fraud_terms) and (
        has_partner or any(term in compact for term in betrayal_terms)
    ):
        if is_continuation:
            return (
                "听起来这些细节让您更清楚，损失的不只是钱，还有被利用和被欺骗后的信任感。"
                "先暂停继续转账、借贷或私下协商，把转账记录、聊天记录、对方身份信息和时间线集中保存；"
                "同时告诉一位可信任的人，避免在情绪最强烈时独自做决定。"
                "现在最迫切的是确认人身安全、尽快止损，还是先处理停不下来的自责和愤怒？"
            )
        return (
            "听起来这不只是感情上的伤害，还叠加了金钱损失和被欺骗，"
            "所以会觉得愤怒、羞耻，甚至觉得“一辈子都毁了”。"
            "这些感受很重，但眼下的损失不能直接定义您后面的全部生活。"
            "先暂停继续转账、借贷或单独协商，把转账记录、聊天记录和时间线保存好，"
            "再找一位可信任的人陪您处理止损和求助。"
            "现在最需要先确认人身安全、整理证据止损，还是先让情绪稳下来？"
        )

    disconnect_terms = [
        "没有心灵交流",
        "无话可说",
        "没话说",
        "没有共同话题",
        "越来越冷淡",
        "不愿沟通",
        "不想沟通",
        "不分享",
        "敷衍",
        "冷战",
        "疏远",
    ]
    if has_partner and any(term in compact for term in disconnect_terms):
        if is_continuation:
            return (
                "听起来这段关系不是突然变淡，而是有一段时间缺少回应和共同参与，"
                "您也因此反复猜测对方是否还在乎。"
                "可以先选定一件具体的小事，用“我感到……，我希望……”说清一次，"
                "再观察对方是否愿意回应和行动，而不是只看一次口头解释。"
                "最近一次明显感到被疏远，是在什么具体情境里？"
            )
        return (
            "听起来您失落的不只是聊天变少，而是亲密感在慢慢变淡，"
            "这会让人反复猜对方是不是不在乎了。"
            "先不用一次给关系下结论，可以约一个不被手机打断的时间，"
            "只谈一件具体的相处变化，并说出您希望对方做的一个行动。"
            "这段疏远是发生在某件事之后，还是已经持续一段时间了？"
        )

    infant_terms = ["宝宝", "婴儿", "喂奶", "坐月子", "产后", "带娃"]
    parenting_distress_terms = [
        "没有一天快乐",
        "没有一天我是快乐",
        "不快乐",
        "开心不起来",
        "想哭",
        "崩溃",
        "撑不住",
        "失去自己",
        "累到",
    ]
    if any(term in compact for term in infant_terms) and any(
        term in compact for term in parenting_distress_terms
    ):
        return (
            "听起来照护小宝宝已经持续消耗了您很多精力，"
            "连续一段时间几乎感受不到快乐并不是“矫情”，也值得认真对待。"
            "今天可以先告诉一位可信任的家人，请对方实际替您分担一段睡眠或照护任务；"
            "如果这种状态持续两周以上，或已经影响吃饭、睡眠和日常照顾，请尽快做专业评估。"
            "这段时间里，有没有出现过想伤害自己或宝宝、或者觉得自己撑不下去的念头？"
        )
    return None


def _priority_psychosocial_topic(text: str) -> str:
    compact = re.sub(r"\s+", "", str(text or ""))
    if any(term in compact for term in ["累赘", "拖累家里人", "家里的负担"]):
        return "negative_cognition"
    if any(
        term in compact
        for term in ["情绪一会儿好", "情绪一会好", "一会儿特别差"]
    ):
        return "mood"
    if any(
        term in compact
        for term in ["叫我出去活动", "叫我出去走走", "一点都不想去"]
    ):
        return "interest"
    if any(
        term in compact
        for term in ["反复问同一个问题", "重复问同一个问题", "反复问家人"]
    ):
        return "cognition"
    return ""


def _third_party_risk_relation(text: str) -> str:
    compact = re.sub(r"\s+", "", str(text or ""))
    clauses = [
        clause
        for clause in re.split(r"[。！!？?；;\n]+", compact)
        if clause
    ]
    for clause in clauses:
        for person in sorted(
            THIRD_PARTY_RISK_PERSONS,
            key=len,
            reverse=True,
        ):
            person_matches = list(re.finditer(person, clause))
            if not person_matches:
                continue
            for term in THIRD_PARTY_SAFETY_TERMS:
                if not has_any_unnegated_keyword(clause, [term]):
                    continue
                term_matches = list(re.finditer(term, clause))
                if not term_matches:
                    continue
                if any(
                    abs(person_match.start() - term_match.start()) <= 24
                    for person_match in person_matches
                    for term_match in term_matches
                ):
                    return person
    return ""


def _third_party_subject_present(text: str) -> bool:
    compact = re.sub(r"\s+", "", str(text or ""))
    return any(person in compact for person in THIRD_PARTY_RISK_PERSONS)


def _is_general_psychological_question(
    text: str,
    analysis: UtteranceAnalysis,
) -> bool:
    compact = re.sub(r"\s+", "", str(text or ""))
    question_core = compact.rstrip("？?")
    has_question_mark = "？" in compact or "?" in compact
    load_terms = [
        "压力",
        "压抑",
        "焦虑",
        "心烦",
        "痛苦",
        "无力",
        "社交",
        "工作",
        "单位",
        "认知",
        "反应慢",
        "被辞退",
        "没胃口",
        "心事重重",
    ]
    load_count = sum(term in compact for term in load_terms)
    high_load_statement = (
        (len(compact) >= 80 and load_count >= 2)
        or (len(compact) >= 30 and load_count >= 3)
    )
    psychosocial_priority = any(
        term in compact for term in CAREGIVING_TRANSITION_TERMS
    ) or (
        any(term in compact for term in PSYCHOSOCIAL_RELATION_SUBJECTS)
        and any(term in compact for term in PSYCHOSOCIAL_RELATION_CONTEXT)
    )
    looks_interrogative = has_question_mark and (
        question_core.endswith(("吗", "呢", "么"))
        or len(question_core) >= 12
    )
    if (
        not looks_interrogative
        and not high_load_statement
        and not psychosocial_priority
        and not any(
            pattern in compact for pattern in GENERAL_QUESTION_PATTERNS
        )
    ):
        return False
    if psychosocial_priority and not _third_party_risk_relation(compact):
        return not has_any_unnegated_keyword(compact, SAFETY_WORDS)
    assessment_topic_terms = [
        "睡",
        "胃口",
        "身体",
        "心情",
        "情绪",
        "记性",
        "注意力",
        "孤单",
        "孤独",
        "兴趣",
        "没劲",
    ]
    if any(term in compact for term in assessment_topic_terms) and any(
        marker in compact
        for marker in ["怎么样", "怎样了", "好不好", "是否", "有没有"]
    ):
        return False
    if _third_party_risk_relation(compact):
        return False
    if has_any_unnegated_keyword(compact, SAFETY_WORDS):
        return False
    if any(
        phrase in compact
        for phrase in [
            "帮帮我",
            "救命",
            "我需要帮助",
            "不知道怎么办",
            "我不想说",
            "我不想聊",
            "我先不说",
            "先不聊了",
        ]
    ):
        return False
    strong_body_terms = [
        "胸痛",
        "喘不上气",
        "呼吸困难",
        "晕倒",
        "意识不清",
        "大出血",
    ]
    current_emergency_markers = ["现在", "正在", "刚刚", "刚才", "此刻"]
    for term in strong_body_terms:
        for match in re.finditer(term, compact):
            nearby = compact[
                max(0, match.start() - 10) : min(
                    len(compact),
                    match.end() + 10,
                )
            ]
            if any(marker in nearby for marker in current_emergency_markers):
                return False
    return True


def _pick_reply_variant(options: list[str], text: str, salt: str) -> str:
    digest = hashlib.sha256(f"{salt}:{text}".encode("utf-8")).digest()
    turn_match = re.search(r":(\d+)$", salt)
    rotation = int(turn_match.group(1)) if turn_match else 0
    index = (int.from_bytes(digest[:4], "big") + rotation) % len(options)
    return options[index]


def _pick_question_variant(
    options: list[str],
    text: str,
    salt: str,
    state: InterviewState,
) -> str:
    for attempt in range(len(options) + 2):
        candidate = _pick_reply_variant(
            options,
            text,
            f"{salt}:attempt-{attempt}",
        )
        normalized = _normalise_for_repetition(candidate)
        repeated = any(
            SequenceMatcher(None, normalized, previous).ratio() >= 0.9
            for previous in state.asked_questions
            if previous
        )
        if not repeated:
            return candidate
    return options[-1]


def _timed_chat(method):
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return method(self, *args, **kwargs)
        finally:
            self.last_latency_ms = round((time.perf_counter() - started) * 1000, 2)

    return wrapper


def _last_user_text(messages: list[dict[str, str]]) -> str | None:
    for item in reversed(messages or []):
        if item.get("role") == "user" and item.get("text"):
            return item["text"]
    if messages and messages[-1].get("text"):
        return messages[-1]["text"]
    return None


def _as_openai_messages(messages: list[dict[str, str]], system: str) -> list[dict[str, str]]:
    result = [{"role": "system", "content": system}]
    for item in messages[-8:]:
        role = item.get("role", "user")
        role = role if role in {"user", "assistant"} else "user"
        text = item.get("text", "")
        if text:
            result.append({"role": role, "content": text})
    return result


class AgentAdapter:
    """Stateful adaptive interviewer with an optional OpenAI enhancement."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        base_url: str | None = os.getenv("OPENAI_BASE_URL"),
        temperature: float = 0.35,
        enable_local_rewrite: bool = False,
        enable_local_semantics: bool = False,
        enable_local_action_rerank: bool = False,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.base_url = base_url or None
        self.temperature = temperature
        self.enable_local_rewrite = enable_local_rewrite
        self.enable_local_semantics = enable_local_semantics
        self.enable_local_action_rerank = enable_local_action_rerank
        self._sessions: dict[str, InterviewState] = {}
        self._client = None
        self._client_error: str | None = None
        self._reply_cache: dict[tuple[str, str, str], str] = {}
        self._intent_cache: dict[str, dict | None] = {}
        self._semantic_cache: dict[str, TurnSemantics] = {}
        self.last_engine = "local"
        self.last_llm_error: str | None = None
        self.last_latency_ms = 0.0
        self.last_fastpath_reason = ""
        self.last_prompt_version = ""

    def set_api_key(self, api_key: str | None) -> None:
        self.api_key = api_key or self.api_key
        self._client = None
        self._client_error = None
        self.last_llm_error = None
        self._reply_cache.clear()

    def warmup(self) -> dict:
        """Preload local models so the first chat turn has no model-loading delay."""
        self._intent_prediction("最近睡得怎么样", "interview")
        try:
            from elderly_depression.prompt_registry import (
                load_prompt,
                prompt_versions,
            )

            load_prompt("interview", current_topic="睡眠与精力")
            load_prompt("companion")
            prompts = {
                "ready": True,
                "versions": prompt_versions(),
            }
        except Exception as exc:
            prompts = {"ready": False, "error": str(exc), "versions": {}}
        try:
            from elderly_depression.dialogue_response_policy import (
                warmup_response_policy,
            )

            response_policy = warmup_response_policy()
        except Exception as exc:
            response_policy = {"ready": False, "error": str(exc)}
        try:
            from elderly_depression.local_rewriter import warmup_local_rewriter

            local_rewriter = (
                warmup_local_rewriter(wait=False)
                if self.enable_local_rewrite
                else {"ready": False, "started": False, "reason": "disabled"}
            )
        except Exception as exc:
            local_rewriter = {"ready": False, "error": str(exc)}
        try:
            from elderly_depression.local_semantic_runtime import (
                warmup_semantic_runtime,
            )

            local_semantics = (
                warmup_semantic_runtime(wait=False)
                if self.enable_local_semantics
                else {"ready": False, "started": False, "reason": "disabled"}
            )
        except Exception as exc:
            local_semantics = {"ready": False, "error": str(exc)}
        return {
            "intent_cache": bool(self._intent_cache),
            "response_policy": response_policy,
            "local_rewriter": local_rewriter,
            "local_semantics": local_semantics,
            "prompts": prompts,
        }

    def _session(self, session_id: str | None, context: dict[str, Any] | None) -> InterviewState:
        sid = session_id or (context or {}).get("session_id") or "default"
        mode = (context or {}).get("mode", "interview")
        key = f"{mode}:{sid}"
        state = self._sessions.setdefault(key, InterviewState())
        context = context or {}
        assessment_keys = [
            "age",
            "gender",
            "married",
            "comorbidity_count",
            "sleep_quality",
            "self_rated_health",
            "scale_name",
            "scale_score",
            "scale_level",
            "focus_topic",
            "focus_label",
            "focus_item",
        ]
        for field_name in assessment_keys:
            value = context.get(field_name)
            if value is not None and value != "":
                state.assessment_context[field_name] = value
        if not state.clinical_agenda:
            state.clinical_agenda = build_clinical_agenda(state.assessment_context)
        focus_topic = str(context.get("focus_topic") or "")
        if state.turn_count == 0 and focus_topic in VALID_TOPIC_KEYS:
            state.current_topic = focus_topic
        return state

    @staticmethod
    def _remember_asked_questions(
        state: InterviewState,
        reply: str,
    ) -> None:
        known = set(state.asked_questions)
        for question in _extract_questions(reply):
            if question not in known:
                state.asked_questions.append(question)
                known.add(question)

    @classmethod
    def _sync_asked_questions(
        cls,
        state: InterviewState,
        messages: list[dict[str, str]],
    ) -> None:
        for item in messages or []:
            if item.get("role") == "assistant" and item.get("text"):
                cls._remember_asked_questions(state, str(item["text"]))

    @staticmethod
    def _is_repeated_user_message(
        state: InterviewState,
        text: str,
    ) -> bool:
        current = _normalise_for_repetition(text)
        previous = state.last_user_signature
        if len(current) < 8 or not previous:
            return False
        if current == previous:
            return True
        if abs(len(current) - len(previous)) > max(6, len(current) // 4):
            return False
        return SequenceMatcher(None, current, previous).ratio() >= 0.92

    @staticmethod
    def _is_post_screening_resume_request(text: str) -> bool:
        compact = re.sub(r"\s+", "", text)
        return any(
            marker in compact
            for marker in [
                "继续聊",
                "接着聊",
                "再说说",
                "还想聊",
                "继续问",
                "接着问",
                "聊身体和心情",
            ]
        )

    @staticmethod
    def _screening_complete(state: InterviewState) -> bool:
        return VALID_TOPIC_KEYS.issubset(state.covered)

    @staticmethod
    def _clear_stale_covered_pending(state: InterviewState) -> None:
        pending_topic = state.pending_topic
        slot = state.pending_slot or ""
        stale_topic = (
            pending_topic
            if pending_topic in VALID_TOPIC_KEYS
            else slot.removeprefix("core_").removeprefix("generic_followup_")
        )
        if (
            stale_topic in state.covered
            and (
                slot.startswith("core_")
                or slot.startswith("generic_followup_")
            )
        ):
            state.pending_slot = None
            state.pending_topic = None

    @staticmethod
    def _screening_complete_reply() -> str:
        return (
            "这些基础问题前面已经聊过了，我不再重复逐项追问。"
            "您可以直接补充最近新出现或变化的一件事，或者先休息一下。"
        )

    @classmethod
    def _repeated_user_reply(
        cls,
        state: InterviewState,
        text: str,
    ) -> str:
        state.pending_slot = None
        state.pending_topic = None
        if state.last_route in {
            "general_psychological_question",
            "general_psychological_continuation",
        }:
            return (
                "明白，您是想把刚才的问题说得更明确一些，不用重复回答。"
                "我们换一个更具体的角度：先分清这件事最影响您的，"
                "是害怕被看见、担心吃亏，还是已经出现回避和自我封闭？"
            )
        remembered = re.sub(r"\s+", " ", text).strip()
        if len(remembered) > 32:
            remembered = remembered[:32].rstrip("，。；、 ") + "…"
        return (
            f"我记得您刚才说过“{remembered}”，这一点不用重新回答。"
            "如果还有变化，补充一个新细节就可以；没有的话，我们也可以先停在这里。"
        )

    @staticmethod
    def _question_is_repeated(
        state: InterviewState,
        question: str,
    ) -> bool:
        normalized = _normalise_for_repetition(question)
        if not normalized:
            return False
        if normalized in state.asked_questions:
            return True
        return any(
            SequenceMatcher(None, normalized, previous).ratio() >= 0.93
            for previous in state.asked_questions
            if previous
        )

    def _guard_repeated_question(
        self,
        state: InterviewState,
        reply: str,
        mode: str,
    ) -> str:
        if mode != "interview":
            return reply
        questions = _extract_questions(reply)
        if not questions or not all(
            self._question_is_repeated(state, question)
            for question in questions
        ):
            return reply
        if state.last_reply:
            previous = _normalise_for_repetition(state.last_reply)
            current = _normalise_for_repetition(reply)
            if SequenceMatcher(None, previous, current).ratio() < 0.86:
                return reply
        state.pending_slot = None
        state.pending_topic = None
        next_topic = self._next_uncovered(state)
        if next_topic:
            state.current_topic = next_topic.key
            state.pending_topic = next_topic.key
            state.pending_slot = f"core_{next_topic.key}"
            return (
                "这一点前面已经问过，我不再重复。\n\n"
                f"{self._ask_fresh_topic(state, next_topic.key)}"
            )
        return self._screening_complete_reply()

    def _commit_reply(
        self,
        state: InterviewState,
        reply: str,
        mode: str,
        guard_repetition: bool = True,
    ) -> str:
        safety_routes = {
            "safety_rule",
            "third_party_safety",
            "clinical_red_flag",
        }
        if guard_repetition and self.last_fastpath_reason not in safety_routes:
            reply = self._guard_repeated_question(state, reply, mode)
            if (
                state.last_reply
                and len(re.sub(r"\s+", "", state.last_user_text or "")) >= 32
            ):
                previous = _normalise_for_repetition(state.last_reply)
                current = _normalise_for_repetition(reply)
                if (
                    previous
                    and current
                    and SequenceMatcher(None, previous, current).ratio() >= 0.96
                ):
                    reply = self._avoid_repeated_reply(
                        state,
                        reply,
                        mode,
                        state.last_user_text,
                    )
        reply = self._ensure_detail_grounding(state, reply, mode)
        if (
            self.enable_local_rewrite
            and not state.safety_flagged
            and not any(
                term in reply
                for term in ["120", "110", "12356", "自杀", "自伤", "当前安全"]
            )
            and 30 <= len(re.sub(r"\s+", "", reply)) <= 320
        ):
            try:
                from elderly_depression.local_rewriter import rewrite_draft

                reply = rewrite_draft(state.last_user_text, reply)
            except Exception:
                pass
        self._align_pending_slot_with_reply(state, reply)
        state.last_reply = reply
        state.last_route = self.last_fastpath_reason
        self._remember_asked_questions(state, reply)
        return reply

    @staticmethod
    def _align_pending_slot_with_reply(
        state: InterviewState,
        reply: str,
    ) -> None:
        if not reply:
            return
        if state.pending_slot in {
            "safety_followup",
            "help_triage",
            "support_preference",
            "alliance_repair",
            "general_medical_followup",
        } or state.pending_slot in SLEEP_EXERCISE_PENDING_SLOTS:
            return
        compact = re.sub(r"\s+", "", reply)
        if any(
            phrase in compact
            for phrase in ["几点结束健身", "健身结束", "运动结束"]
        ):
            AgentAdapter._mark_sleep_exercise_timing(state)
            return
        if any(
            phrase in compact
            for phrase in [
                "入睡困难",
                "半夜容易醒",
                "醒得太早",
                "醒来还能再睡着",
                "醒了以后还能再睡着",
            ]
        ):
            state.current_topic = "sleep"
            state.pending_topic = "sleep"
            state.pending_slot = "core_sleep"
            return
        asks_wake = any(
            phrase in compact
            for phrase in [
                "几点起床",
                "几点起",
                "起床时间",
                "早上几点",
            ]
        )
        asks_bedtime = any(
            phrase in compact
            for phrase in [
                "几点上床",
                "几点睡",
                "晚上几点",
                "上床时间",
            ]
        )
        if asks_wake and asks_bedtime:
            state.current_topic = "sleep"
            state.pending_topic = "sleep"
            state.pending_slot = "sleep_schedule"
        elif asks_wake:
            state.current_topic = "sleep"
            state.pending_topic = "sleep"
            state.pending_slot = "sleep_wake_time"
        elif asks_bedtime:
            state.current_topic = "sleep"
            state.pending_topic = "sleep"
            state.pending_slot = "sleep_bedtime"

    @staticmethod
    def _ensure_detail_grounding(
        state: InterviewState,
        reply: str,
        mode: str,
    ) -> str:
        user_text = re.sub(r"\s+", "", state.last_user_text or "")
        anchor_text = re.sub(
            r"\s+",
            "",
            f"{state.previous_focus_text or ''}{state.last_user_text or ''}",
        )
        compact_reply = re.sub(r"\s+", "", reply or "")
        if len(user_text) < 32 or not compact_reply:
            return reply
        if state.safety_flagged:
            return reply
        if any(
            phrase in compact_reply
            for phrase in [
                "听起来",
                "明白",
                "理解",
                "听到",
                "您提到",
                "您说的",
                "您补充",
                "这段",
                "这些具体",
                "记下",
            ]
        ):
            return reply
        if any(
            phrase in compact_reply
            for phrase in ["谢谢您今天", "今天先聊到", "这些基础问题前面已经聊过"]
        ):
            return reply

        anchor_groups = [
            (
                "睡眠和作息",
                [
                    "睡不着",
                    "睡不好",
                    "睡得晚",
                    "晚睡",
                    "失眠",
                    "半夜醒",
                    "早醒",
                    "作息",
                    "夜不能寐",
                ],
            ),
            (
                "家人和照护",
                ["孩子", "儿子", "女儿", "孙子", "孙女", "老伴", "父母", "照护", "带孩子"],
            ),
            (
                "这段相处",
                [
                    "舍友",
                    "室友",
                    "宿舍",
                    "男友",
                    "女友",
                    "男朋友",
                    "女朋友",
                    "关系",
                    "相处",
                    "分手",
                ],
            ),
            (
                "做事和注意力",
                ["工作", "同事", "领导", "被辞退", "注意力", "记不住", "反应慢", "学习"],
            ),
            (
                "身体不适",
                ["疼", "痛", "乏力", "没力气", "头晕", "心慌", "胸闷", "吃不下", "没胃口"],
            ),
            (
                "孤单和相处",
                [
                    "孤单",
                    "孤独",
                    "没人说话",
                    "没人陪",
                    "没人理解",
                    "没有一个人理解",
                    "倾诉",
                    "怕人烦",
                    "朋友",
                    "邻居",
                ],
            ),
            (
                "反复出现的想法和行为",
                [
                    "过度关注",
                    "控制不住",
                    "停不下来",
                    "反复检查",
                    "重复",
                    "冲动",
                    "害怕自己",
                ],
            ),
            (
                "难受和压力",
                ["难受", "压力", "低落", "委屈", "烦", "心里堵", "想哭"],
            ),
        ]
        focus_label = "这些具体经历"
        earliest_position = len(anchor_text) + 1
        for label, terms in anchor_groups:
            positions = [
                anchor_text.find(term)
                for term in terms
                if term in anchor_text
            ]
            if positions and min(positions) < earliest_position:
                earliest_position = min(positions)
                focus_label = label
        variants = [
            f"您补充的{focus_label}细节我听到了。",
            f"我记下了您说的{focus_label}。",
            f"关于{focus_label}，您刚才补充得很具体。",
            f"我听到了您补充的{focus_label}情况。",
        ]
        if mode == "companion":
            variants = [
                f"我听到了您说的{focus_label}。",
                f"您刚才提到的{focus_label}，我记下了。",
                f"关于{focus_label}，我在认真听。",
            ]
        digest = hashlib.md5(
            f"{focus_label}:{state.turn_count}:{user_text[:32]}".encode("utf-8")
        ).hexdigest()
        prefix = variants[int(digest[:8], 16) % len(variants)]
        return f"{prefix}{reply}"

    @staticmethod
    def greeting(mode: str = "interview") -> str:
        if mode == "companion":
            return COMPANION_GREETING
        topic = TOPICS[0]
        return "您好，我先陪您慢慢聊一会儿。不用着急，想到哪说到哪。\n\n" + topic.opening

    @_timed_chat
    def chat(
        self,
        messages: list[dict[str, str]],
        context: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> str:
        self.last_llm_error = None
        self.last_fastpath_reason = ""
        context = context or {}
        mode = str(context.get("mode", "interview"))
        cloud_consent = bool(context.get("cloud_consent", False))
        if context.get("api_key"):
            self.set_api_key(str(context["api_key"]))

        state = self._session(session_id, context)
        text = _last_user_text(messages)
        state.last_user_text = text

        if not text:
            reply = self.greeting(mode)
            reply = self._commit_reply(state, reply, mode)
            self.last_fastpath_reason = "greeting"
            return reply

        self._sync_asked_questions(state, messages)
        repeated_user_message = self._is_repeated_user_message(state, text)
        normalized_user_text = _normalise_for_repetition(text)
        if normalized_user_text:
            state.last_user_signature = normalized_user_text
        analysis = analyze_utterance(text)
        acute_illness_sleep = self._is_acute_illness_sleep(text)
        had_sleep_cue = "睡眠差" in state.risk_cues
        had_sleep_finding = state.clinical_findings.get("sleep")
        state.previous_focus_text = state.last_focus_text
        state.previous_topic = state.current_topic
        state.last_focus_text = analysis.focus_text
        state.last_focus_reason = analysis.focus_reason
        state.last_positive_context = analysis.positive_context
        cues_before_turn = list(state.risk_cues)
        self._record_cues(state, text, analysis)
        self._retrieve_guidance(state, text, analysis)
        self._retrieve_medlineplus(state, text, analysis)
        self._update_clinical_findings(state, text)
        if acute_illness_sleep:
            if not had_sleep_cue and "睡眠差" in state.risk_cues:
                state.risk_cues.remove("睡眠差")
            if had_sleep_finding is None and state.clinical_findings.get("sleep"):
                state.clinical_findings.pop("sleep", None)
                try:
                    from elderly_depression.clinical_interview import (
                        build_clinical_summary,
                    )

                    state.clinical_summary = build_clinical_summary(
                        state.clinical_findings
                    )
                except Exception:
                    pass
        self._extract_facts(state, text)
        self._update_memory_summary(state, messages)
        state.turn_count += 1
        semantic_focus = analysis.focus_text or text
        deterministic_topics = self._mentioned_topics(semantic_focus)
        professional_hint = self._professional_keyword_intent(semantic_focus)
        semantics = self._analyze_turn_semantics(
            state,
            text,
            analysis,
            deterministic_topics,
            professional_hint,
        )
        state.semantic_analysis = semantics.as_dict()
        topic_decision = self._resolve_turn_topic(
            state,
            text,
            analysis,
            semantic_topics=semantics.topics,
        )
        self._apply_turn_topic(state, topic_decision)
        self._build_clinical_plan(
            state,
            topic_decision,
            semantics,
            text,
        )
        third_party_context = text
        if state.last_route == "third_party_safety":
            third_party_context = f"{state.previous_focus_text}\n{text}"
        third_party_relation = _third_party_risk_relation(third_party_context)
        if third_party_relation:
            state.risk_cues = cues_before_turn
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "third_party_safety"
            reply = self._third_party_safety_reply(
                third_party_relation,
                third_party_context,
                is_followup=state.last_route == "third_party_safety",
            )
            return self._commit_reply(state, reply, mode)
        try:
            from elderly_depression.clinical_triage import assess_red_flags

            clinical_alert = assess_red_flags(text)
        except Exception:
            clinical_alert = None
        if clinical_alert:
            state.clinical_alert = clinical_alert
            if clinical_alert.get("level") == "emergency" and any(
                marker in clinical_alert.get("reason", "")
                for marker in ["自伤", "药物过量", "重复服药"]
            ):
                state.safety_flagged = True
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "clinical_red_flag"
            reply = str(clinical_alert.get("message") or "请尽快联系家人或医生评估。")
            return self._commit_reply(state, reply, mode)
        if self._contains_safety(text):
            state.safety_flagged = True
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "safety_rule"
            if state.pending_slot == "safety_followup":
                state.pending_slot = None
                state.safety_plan_status = "emergency_referral"
                reply = (
                    "您刚才的话让我很担心，这需要马上联系真人帮助。"
                    "请立即拨打 120、110 或心理援助热线 12356，并让身边的人陪着您。"
                    "先把可能伤害自己的物品移开，不要独处。"
                )
            else:
                state.pending_slot = "safety_followup"
                state.pending_topic = "safety"
                state.safety_plan_status = "checking"
                reply = SAFETY_REPLY if mode != "companion" else COMPANION_SAFETY_REPLY
            reply = self._commit_reply(state, reply, mode)
            return reply

        boundary_reply = self._medical_boundary_reply(text)
        if boundary_reply:
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "medical_boundary"
            return self._commit_reply(state, boundary_reply, mode)

        cache_key = (
            str(mode),
            str(session_id or context.get("session_id") or "default"),
            re.sub(r"\s+", "", text),
        )
        if repeated_user_message and cache_key not in self._reply_cache:
            self._clear_stale_covered_pending(state)
            reply = self._repeated_user_reply(state, text)
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "repeated_user_message"
            return self._commit_reply(state, reply, mode)

        complex_detail_reply = self._handle_complex_psychosocial_detail(
            state,
            text,
            analysis,
            mode,
        )
        if complex_detail_reply:
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "complex_psychosocial_detail"
            return self._commit_reply(state, complex_detail_reply, mode)

        help_reply = self._handle_help_request(state, text, analysis)
        if help_reply:
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "help_request"
            return self._commit_reply(state, help_reply, mode)

        general_medical_reply = (
            None
            if state.pending_slot == "general_medical_followup"
            else self._handle_general_medical(state, text)
        )
        if general_medical_reply:
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "medical_knowledge"
            return self._commit_reply(state, general_medical_reply, mode)

        general_question_reply = self._handle_general_psychological_question(
            state,
            text,
            analysis,
            mode,
        )
        if general_question_reply:
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "general_psychological_question"
            return self._commit_reply(state, general_question_reply, mode)

        repair_reply = self._handle_alliance_repair(state, text)
        if repair_reply:
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "alliance_repair"
            return self._commit_reply(state, repair_reply, mode)

        correction_reply = self._handle_user_correction(state, text)
        if correction_reply:
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "user_correction"
            return self._commit_reply(state, correction_reply, mode)

        boundary_reply = self._handle_soft_conversation_boundary(state, text)
        if boundary_reply:
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "conversation_boundary"
            return self._commit_reply(state, boundary_reply, mode)

        acute_illness_reply = self._handle_acute_illness_sleep(
            state,
            text,
            mode,
            analysis,
        )
        if acute_illness_reply:
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "acute_illness_sleep"
            return self._commit_reply(state, acute_illness_reply, mode)

        if (
            mode == "interview"
            and self._screening_complete(state)
            and self._is_post_screening_resume_request(text)
        ):
            self._clear_stale_covered_pending(state)
            reply = (
                "这些基础问题已经聊完了，我不会重新逐项问一遍。"
                "您可以补充最近身体上或心情里新出现、和之前不一样的一件事，"
                "或者我们先停在这里。"
            )
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "post_screening_resume"
            return self._commit_reply(state, reply, mode)

        contextual_reply = self._handle_positive_or_recovery_context(
            state,
            text,
            mode,
            analysis,
        )
        if contextual_reply:
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "positive_or_recovery_context"
            return self._commit_reply(state, contextual_reply, mode)

        positive_short_reply = self._handle_positive_short_answer(
            state,
            text,
            analysis,
        )
        if positive_short_reply:
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "positive_short_answer"
            return self._commit_reply(state, positive_short_reply, mode)

        self._clear_stale_topic_slot(state, analysis)

        pending_reply = self._handle_pending_slot(state, text, mode, analysis)
        if pending_reply:
            pending_reply = self._ensure_interview_progress(
                state,
                pending_reply,
                mode,
                attach_existing_question=False,
            )
            self.last_engine = "fastpath"
            self.last_fastpath_reason = "slot_followup"
            return self._commit_reply(state, pending_reply, mode)

        if cache_key in self._reply_cache:
            self.last_engine = "cache"
            reply = self._reply_cache[cache_key]
            reply = self._commit_reply(
                state,
                reply,
                mode,
                guard_repetition=False,
            )
            self.last_fastpath_reason = "response_cache"
            return reply

        model_reply = self._model_fast_reply(state, text, mode, analysis)
        if model_reply:
            model_reply = self._ensure_interview_progress(
                state,
                model_reply,
                mode,
            )
            model_reply = self._avoid_repeated_reply(
                state,
                model_reply,
                mode,
                text,
            )
            if mode == "companion" and any(
                phrase in text
                for phrase in ["难受", "烦", "孤单", "孤独", "没用", "负担"]
            ):
                state.pending_slot = "support_preference"
                state.support_preference_topic = (
                    self._companion_keyword_intent(text)
                    or state.current_topic
                )
            self.last_engine = "fastpath"
            model_reply = self._commit_reply(state, model_reply, mode)
            self.last_fastpath_reason = "intent_model"
            return model_reply

        use_fastpath = (
            not self.api_key
            or not cloud_consent
            or self._should_use_fastpath(
                mode,
                text,
                analysis.focus_text,
            )
        )
        if self.api_key and cloud_consent and not use_fastpath:
            llm_reply = self._try_llm_reply(messages, context, state, text, mode)
            if llm_reply:
                llm_reply = self._ensure_interview_progress(
                    state,
                    llm_reply,
                    mode,
                )
                self.last_engine = "llm"
                self.last_fastpath_reason = "llm"
                self._reply_cache[cache_key] = llm_reply
                if len(self._reply_cache) > 200:
                    self._reply_cache.pop(next(iter(self._reply_cache)))
                llm_reply = self._commit_reply(state, llm_reply, mode)
                return llm_reply
            self.last_llm_error = self._client_error
            self.last_fastpath_reason = "llm_fallback"

        self.last_engine = "fastpath" if use_fastpath else "local"
        if not self.last_llm_error:
            self.last_fastpath_reason = (
                "keyword_or_rule" if use_fastpath else "local_fallback"
            )
        try:
            reply = (
                self._rule_reply(state, text, analysis)
                if mode != "companion"
                else self._companion_rule_reply(state, text, analysis)
            )
            reply = self._ensure_interview_progress(
                state,
                reply,
                mode,
                attach_existing_question=True,
            )
            reply = self._avoid_repeated_reply(
                state,
                reply,
                mode,
                text,
            )
        except Exception:
            reply = "我刚才没接好话头。您别着急，再说一遍就好，我会继续在这里听着。"
        return self._commit_reply(state, reply, mode)

    @staticmethod
    def _is_greeting(text: str) -> bool:
        compact = re.sub(r"\s+", "", text)
        return any(word in compact for word in GREETING_WORDS)

    @staticmethod
    def _is_acute_illness_sleep(text: str) -> bool:
        compact = re.sub(r"\s+", "", text)
        return any(term in compact for term in ACUTE_ILLNESS_TERMS) and any(
            term in compact for term in ACUTE_SLEEP_TERMS
        )

    def _handle_acute_illness_sleep(
        self,
        state: InterviewState,
        text: str,
        mode: str,
        analysis: UtteranceAnalysis,
    ) -> str | None:
        focus = analysis.focus_text or text
        compact = re.sub(r"\s+", "", focus)
        followup = state.pending_slot == "acute_illness_sleep"
        if not followup and not self._is_acute_illness_sleep(text):
            return None
        state.current_topic = "sleep"
        state.pending_topic = "sleep"
        if not followup:
            state.pending_slot = "acute_illness_sleep"
            if mode == "companion":
                return (
                    "感冒了睡得不踏实确实挺难受。"
                    "现在最明显的是鼻塞、咳嗽，还是发热没力气？"
                )
            return (
                "感冒时鼻塞、咳嗽或身上不舒服确实会影响睡眠，"
                "这两天先把它看作感冒期间的暂时变化。"
                "现在最影响入睡的是鼻塞、咳嗽，还是发热难受？"
            )

        state.pending_slot = None
        state.pending_topic = None
        state.addressed_issues.add("acute_illness_sleep")
        if any(term in compact for term in ["喘不上气", "呼吸困难", "胸口"]):
            return (
                "感冒期间出现喘不上气或胸口不适需要尽快就医，不要继续等待。"
                "现在就联系家人，必要时拨打 120。"
            )
        if any(term in compact for term in ["发热", "发烧"]):
            return (
                "发热时睡眠变浅很常见。先休息、补水并按医嘱处理感冒；"
                "如果高热不退、意识不清或呼吸困难，要及时就医。"
                "白天会不会明显没精神？"
            )
        if any(term in compact for term in ["鼻塞", "咳嗽", "嗓子", "喉咙"]):
            return (
                "主要是鼻塞或咳嗽，确实容易让人睡不踏实。"
                "感冒这几天先以休息和对症处理为主；如果症状持续加重或呼吸不畅，要及时就医。"
                "白天精神受影响吗？"
            )
        return (
            "明白，这是感冒期间出现的睡眠变化，我先不把它当成长期失眠。"
            "如果感冒好转后睡眠仍然不好，再继续观察。"
            "感冒现在大概持续几天了？"
        )

    def _handle_positive_or_recovery_context(
        self,
        state: InterviewState,
        text: str,
        mode: str,
        analysis: UtteranceAnalysis,
    ) -> str | None:
        compact = re.sub(r"\s+", "", text)
        previous = re.sub(r"\s+", "", state.previous_focus_text or "")
        recovery = any(term in compact for term in RECOVERY_TERMS)
        acute_context = any(term in compact for term in ACUTE_ILLNESS_TERMS) or (
            recovery and any(term in previous for term in ACUTE_ILLNESS_TERMS)
        )
        if acute_context:
            state.pending_slot = "core_somatic"
            state.pending_topic = "somatic"
            state.current_topic = "somatic"
            state.general_medical_id = ""
            state.general_medical_title = ""
            state.general_medical_question = ""
            state.addressed_issues.add("acute_illness_context")
            if recovery:
                if "急性疾病后恢复" not in state.protective_factors:
                    state.protective_factors.append("急性疾病后恢复")
                return (
                    "那就好，感冒好转后还有点乏力很常见，先不把它当成情绪或兴趣的变化。"
                    "现在还有没有咳嗽、鼻塞或明显乏力？"
                )
            return (
                "感冒时没力气很常见，先不急着把它解释成心情或兴趣变差。"
                "现在主要是发热、咳嗽，还是整个人乏力？"
            )

        transient_previous = recovery and any(
            marker in previous for marker in ["这两天", "家里有事", "事情", "临时"]
        ) and any(
            marker in previous for marker in ["烦", "难受", "压力", "情绪"]
        )
        if transient_previous:
            state.pending_slot = "core_mood"
            state.pending_topic = "mood"
            state.current_topic = "mood"
            state.covered.add("mood")
            state.addressed_issues.add("mood_resolved_with_situation")
            state.risk_cues = [
                cue for cue in state.risk_cues if cue != "情绪低落"
            ]
            for key in ["duration", "functional_impact"]:
                state.clinical_findings.pop(key, None)
            try:
                from elderly_depression.clinical_interview import (
                    build_clinical_summary,
                )

                state.clinical_summary = build_clinical_summary(
                    state.clinical_findings
                )
            except Exception:
                pass
            if "压力事件后恢复" not in state.protective_factors:
                state.protective_factors.append("压力事件后恢复")
            return (
                "事情处理完、现在好多了，说明这份烦和具体事情有关，"
                "先不把它当成持续低落。您现在心里基本平稳了吗？"
            )

        if recovery:
            topic = state.pending_topic or state.current_topic
            if topic not in VALID_TOPIC_KEYS:
                topic = "somatic"
            state.current_topic = topic
            state.pending_topic = topic
            state.pending_slot = f"core_{topic}"
            state.addressed_issues.add(f"{topic}_reported_recovery")
            if "近期症状缓解" not in state.protective_factors:
                state.protective_factors.append("近期症状缓解")
            questions = {
                "sleep": "现在睡眠还有没有明显不好？",
                "mood": "现在情绪还有没有明显低落或难受？",
                "interest": "现在兴趣和劲头恢复了一些吗？",
                "somatic": "现在身体还有没有明显不舒服？",
                "cognition": "现在记性和注意力还有没有明显影响？",
                "social": "现在还会不会觉得孤单或没人说话？",
                "negative_cognition": "现在还会不会觉得生活没盼头或自己成了负担？",
            }
            return f"好些了就好。{questions.get(topic, '现在还有没有明显不适？')}"

        hobby = next((term for term in HOBBY_TERMS if term in compact), "")
        likes_hobby = hobby and (
            "喜欢" in compact
            or "爱做" in compact
            or "愿意" in compact
        ) and not any(
            term in compact
            for term in ["不喜欢", "不想", "没兴趣", "提不起"]
        )
        current_interest = any(
            phrase in compact
            for phrase in ["现在也喜欢", "还是喜欢", "还喜欢", "一直喜欢"]
        )
        if likes_hobby or current_interest:
            state.pending_slot = "core_interest"
            state.pending_topic = "interest"
            state.current_topic = "interest"
            if "兴趣保持" not in state.protective_factors:
                state.protective_factors.append("兴趣保持")
            if hobby:
                state.user_facts["爱好"] = hobby
                if any(marker in compact for marker in ["以前", "过去", "曾经"]) and not any(
                    marker in compact
                    for marker in ["现在", "还", "平时", "一直"]
                ):
                    return (
                        f"以前喜欢{hobby}是很好的经历。"
                        f"现在还有兴趣继续{hobby}吗？"
                    )
                return (
                    f"喜欢{hobby}很好，说明您还有愿意投入的活动。"
                    "最近还保持这个习惯吗？"
                )
            state.covered.add("interest")
            state.addressed_issues.add("interest_positive")
            state.risk_cues = [
                cue for cue in state.risk_cues if cue != "兴趣减退"
            ]
            next_topic = self._next_uncovered(state, after="interest")
            if next_topic:
                return (
                    "那就好，说明兴趣还在。\n\n"
                    f"{self._ask_fresh_topic(state, next_topic.key)}"
                )
            return "那就好，说明您还有愿意做的事。"

        positive_activity = any(
            term in compact for term in ["精神不错", "有精神", "心情不错"]
        ) and any(term in compact for term in ["出去", "走了走", "散步", "活动"])
        if positive_activity:
            state.pending_slot = "core_somatic"
            state.pending_topic = "somatic"
            state.current_topic = "somatic"
            if "保持日常活动" not in state.protective_factors:
                state.protective_factors.append("保持日常活动")
            state.addressed_issues.add("positive_activity")
            return (
                "听您说精神不错，还出去走了走，这是很好的状态。"
                "今天活动以后身体感觉怎么样？"
            )
        positive_general = any(
            term in compact
            for term in ["今天挺好", "今天不错", "精神不错", "状态不错", "心情不错"]
        ) and not any(
            term in compact
            for term in [
                "难受",
                "烦",
                "疼",
                "睡不好",
                "没力气",
                "不想",
                "孤单",
                "低落",
                "不舒服",
            ]
        )
        if positive_general:
            state.pending_slot = "core_mood"
            state.pending_topic = "mood"
            state.current_topic = "mood"
            if "总体状态积极" not in state.protective_factors:
                state.protective_factors.append("总体状态积极")
            return "听起来今天状态不错。有没有什么让您觉得舒服的小事？"
        return None

    def _handle_soft_conversation_boundary(
        self,
        state: InterviewState,
        text: str,
    ) -> str | None:
        compact = re.sub(r"\s+", "", text)
        if any(
            phrase in compact
            for phrase in ["换个话题", "换一个话题", "聊点别的"]
        ):
            if state.current_topic:
                state.skipped_topics.add(state.current_topic)
            state.pending_slot = None
            state.pending_topic = None
            next_topic = self._next_uncovered(
                state,
                after=state.current_topic,
            )
            if next_topic:
                return f"好，我们换个方向。{self._ask_topic(state, next_topic)}"
            return self._screening_complete_reply()
        if not any(
            phrase in compact
            for phrase in [
                "不想说",
                "不想聊",
                "不想再聊",
                "不想再讲",
                "不想谈",
                "先不说",
                "别问这个",
            ]
        ):
            return None
        if _third_party_subject_present(compact) and not any(
            phrase in compact
            for phrase in ["我不想说", "我不想聊", "我先不说"]
        ):
            return None
        state.pending_slot = "alliance_repair"
        state.pending_topic = state.current_topic
        return (
            "好，不勉强您说。我们可以先安静一会儿，"
            "或者换一个轻松点的话题。您现在更想安静一下，还是换个话题？"
        )

    def _handle_positive_short_answer(
        self,
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
    ) -> str | None:
        compact = re.sub(r"\s+", "", text)
        positive_compact = compact[1:] if compact.startswith("也") else compact
        fallback_topic = state.pending_topic or state.current_topic
        detected_topic = _positive_topic_answer(text, fallback_topic)
        question_topic = _topic_from_question(state.last_reply)
        exact_positive = (
            positive_compact in POSITIVE_SHORT_ANSWERS
            and len(compact) <= 12
            and not any(
                marker in compact
                for marker in ["因为", "就是", "但是", "不过", "可是", "除了"]
            )
        )
        sleep_positive_present = _has_positive_sleep_statement(text)
        daytime_positive_present = _has_positive_daytime_statement(text)
        sleep_rhythm_context = any(
            marker in compact
            for marker in [
                "调整作息",
                "作息困难",
                "作息没调整",
                "睡得晚",
                "睡的晚",
                "晚睡",
                "入睡晚",
            ]
        )
        compound_sleep_positive = (
            sleep_positive_present
            and daytime_positive_present
            and not sleep_rhythm_context
        )
        if not exact_positive and not detected_topic and not compound_sleep_positive:
            return None
        topic = (
            "sleep"
            if compound_sleep_positive
            else (detected_topic or question_topic or fallback_topic)
        )
        compound_acknowledgement = False
        if topic not in VALID_TOPIC_KEYS:
            topic = "sleep"
        if topic == "sleep":
            last_question = state.last_reply or ""
            daytime_followup = "白天精神" in last_question
            if daytime_followup or daytime_positive_present:
                compound_acknowledgement = compound_sleep_positive
                state.covered.add("sleep")
                state.addressed_issues.update({"sleep", "sleep_quality"})
                state.pending_slot = None
                state.pending_topic = None
                if "睡眠无明显困扰" not in state.protective_factors:
                    state.protective_factors.append("睡眠无明显困扰")
            elif "sleep_positive" not in state.addressed_issues:
                state.pending_slot = "core_sleep"
                state.pending_topic = "sleep"
                state.current_topic = "sleep"
                state.addressed_issues.add("sleep_positive")
                if "睡眠无明显困扰" not in state.protective_factors:
                    state.protective_factors.append("睡眠无明显困扰")
                return "明白，睡眠还可以。白天精神怎么样？"
            else:
                state.covered.add("sleep")
                state.addressed_issues.add("sleep_quality")
                state.pending_slot = None
                state.pending_topic = None
        else:
            state.covered.add(topic)
            state.addressed_issues.add(f"{topic}_positive")
            state.pending_slot = None
            state.pending_topic = None
            factor = {
                "mood": "情绪无明显低落",
                "interest": "兴趣保持",
                "social": "社交状态尚可",
                "somatic": "无明显躯体不适",
                "cognition": "认知状态尚可",
                "negative_cognition": "无望自责不突出",
            }.get(topic)
            if factor and factor not in state.protective_factors:
                state.protective_factors.append(factor)
        acknowledgement = {
            "sleep": "明白，目前睡眠没有明显困扰。",
            "mood": "明白，目前情绪没有明显低落。",
            "interest": "明白，目前兴趣还在。",
            "social": "明白，目前社交状态还可以。",
            "somatic": "明白，目前没有明显身体不适。",
            "cognition": "明白，目前记性和注意力还可以。",
            "negative_cognition": "明白，目前没有明显无望或自责。",
        }.get(topic, "明白，目前这方面还可以。")
        if compound_acknowledgement:
            acknowledgement = "明白，目前睡眠和白天精神都还可以。"
        next_topic = self._next_uncovered(state, after=topic)
        if next_topic:
            return (
                f"{acknowledgement}\n\n"
                f"{self._ask_fresh_topic(state, next_topic.key)}"
            )
        return acknowledgement

    @staticmethod
    def _allowed_semantic_topics() -> list[str]:
        return [topic for topic in TOPIC_PRIORITY if topic != "safety"]

    @staticmethod
    def _allowed_semantic_risk_cues() -> list[str]:
        cues = [label for label, _ in CUE_RULES if label != "保护因素"]
        cues.extend(PROFESSIONAL_CUE_MAP.values())
        return list(dict.fromkeys(cues))

    def _needs_semantic_analysis(
        self,
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
        mentioned: list[str],
        professional: str,
    ) -> bool:
        if (
            not self.enable_local_semantics
            or self._contains_safety(text)
            or _third_party_risk_relation(text)
        ):
            return False
        if mentioned or professional:
            return False
        compact = re.sub(r"\s+", "", analysis.focus_text or text)
        if _short_answer_polarity(analysis.focus_text or text):
            return False
        if _positive_topic_answer(analysis.focus_text or text):
            return False
        if _has_positive_sleep_statement(analysis.focus_text or text):
            return False
        if _has_positive_daytime_statement(analysis.focus_text or text):
            return False
        if len(compact) < 6 and not state.pending_topic:
            return False
        return bool(
            analysis.has_focused_issue
            or state.pending_topic
            or len(compact) >= 10
        )

    def _analyze_turn_semantics(
        self,
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
        mentioned: list[str],
        professional: str,
    ) -> TurnSemantics:
        if not self._needs_semantic_analysis(
            state,
            text,
            analysis,
            mentioned,
            professional,
        ):
            return TurnSemantics(source="rules", error="not_needed")
        focus = analysis.focus_text or text
        cache_key = f"{state.pending_topic or ''}:{focus}"
        if cache_key in self._semantic_cache:
            return self._semantic_cache[cache_key]
        result = analyze_turn_semantics(
            focus,
            pending_topic=state.pending_topic or "",
            allowed_topics=self._allowed_semantic_topics(),
            allowed_risk_cues=self._allowed_semantic_risk_cues(),
            enabled=self.enable_local_semantics,
        )
        supported_cues = {
            label
            for label, words in CUE_RULES
            if label != "保护因素"
            and has_any_unnegated_keyword(focus, words)
        }
        for intent, cue in PROFESSIONAL_CUE_MAP.items():
            if cue not in supported_cues and has_any_unnegated_keyword(
                focus,
                PROFESSIONAL_KEYWORDS.get(intent, []),
            ):
                supported_cues.add(cue)
        if result.risk_cues:
            result = TurnSemantics(
                topics=result.topics,
                facts=result.facts,
                negations=result.negations,
                temporal=result.temporal,
                risk_cues=tuple(
                    cue for cue in result.risk_cues if cue in supported_cues
                ),
                missing_info=result.missing_info,
                confidence=result.confidence,
                source=result.source,
                error=result.error,
            )
        self._semantic_cache[cache_key] = result
        if len(self._semantic_cache) > 256:
            self._semantic_cache.pop(next(iter(self._semantic_cache)))
        if result.topics:
            for cue in result.risk_cues:
                if cue not in state.risk_cues:
                    state.risk_cues.append(cue)
        return result

    def _build_clinical_plan(
        self,
        state: InterviewState,
        decision: TopicDecision,
        semantics: TurnSemantics,
        text: str,
    ) -> ClinicalPlan:
        plan = plan_clinical_action(
            topic=decision.selected_topic,
            addressed_issues=state.addressed_issues,
            clinical_findings=state.clinical_findings,
            semantic_missing_goals=semantics.missing_info,
        )
        if (
            self.enable_local_action_rerank
            and semantics.source == "local_model"
            and len(plan.candidates) > 1
        ):
            action_id, source = rerank_planner_actions(
                text,
                topic=plan.topic,
                pending_topic=state.pending_topic or "",
                candidates=[item.as_dict() for item in plan.candidates],
                enabled=self.enable_local_action_rerank,
            )
            if action_id:
                plan = apply_action_selection(plan, action_id, source=source)
        state.clinical_plan = plan.as_dict()
        return plan

    def _resolve_turn_topic(
        self,
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
        semantic_topics: tuple[str, ...] = (),
    ) -> TopicDecision:
        focus = analysis.focus_text or text
        compact = re.sub(r"\s+", "", focus)
        professional = self._professional_keyword_intent(focus)
        professional_topic = PROFESSIONAL_PARENT_TOPICS.get(professional, "")
        mentioned = self._mentioned_topics(focus)
        for topic in semantic_topics:
            if topic not in mentioned:
                mentioned.append(topic)
        short_answer = _short_answer_polarity(focus) is not None
        elliptical = (
            len(compact) <= 8
            or bool(_parse_clock_times(focus))
            or bool(re.fullmatch(r"[0-9零一二两三四五六七八九十百]+", compact))
        )
        pending_locked = bool(
            state.pending_slot
            and (
                state.pending_slot.startswith("clinical_mood_")
                or state.pending_slot
                in {
                    "safety_followup",
                    "clinical_red_flag",
                    "help_triage",
                    "support_preference",
                    "alliance_repair",
                    "acute_illness_sleep",
                    "general_medical_followup",
                }
            )
        )
        correction = analysis.is_correction or any(
            phrase in compact for phrase in EXPLICIT_CORRECTION_PHRASES
        )
        followup_detail_for_pending = bool(
            not professional_topic
            and not correction
            and (
                (
                    state.pending_topic
                    in {"mood", "negative_cognition", "interest"}
                    and (
                        any(
                            marker in compact
                            for marker in [
                                "影响",
                                "一个多月",
                                "两周",
                                "持续",
                                "都受",
                                "日常",
                                "家务",
                                "出门",
                                "做事",
                            ]
                        )
                        or (
                            "吃饭" in compact
                            and any(
                                marker in compact
                                for marker in ["睡觉", "睡眠", "睡不好"]
                            )
                        )
                    )
                )
                or (
                    state.pending_slot == "help_triage"
                    and any(
                        marker in compact
                        for marker in ["情绪", "身体", "生活问题", "自身安全", "急症"]
                    )
                )
            )
        )
        safety = self._contains_safety(text) or bool(
            _third_party_risk_relation(text)
        )
        return resolve_topic_decision(
            current_topic=state.current_topic,
            pending_topic=state.pending_topic,
            current_turn_topics=mentioned,
            professional_topic=professional_topic,
            is_safety=safety,
            is_correction=correction,
            is_short_answer=short_answer,
            is_elliptical=elliptical,
            pending_locked=pending_locked,
            followup_detail_for_pending=followup_detail_for_pending,
        )

    @staticmethod
    def _apply_turn_topic(
        state: InterviewState,
        decision: TopicDecision,
    ) -> None:
        state.topic_decision = decision.as_dict()
        if decision.should_clear_pending:
            state.pending_slot = None
            state.pending_topic = None
        if (
            decision.explicit_current_turn
            and decision.selected_topic in VALID_TOPIC_KEYS
        ):
            state.current_topic = decision.selected_topic

    @staticmethod
    def _clear_stale_topic_slot(
        state: InterviewState,
        analysis: UtteranceAnalysis,
    ) -> None:
        if not state.pending_topic:
            return
        decision = state.topic_decision
        if decision.get("should_clear_pending"):
            state.pending_slot = None
            state.pending_topic = None
            return
        if decision.get("inherits_pending"):
            return
        focus = analysis.focus_text or analysis.text
        compact = re.sub(r"\s+", "", focus)
        if state.pending_slot and state.pending_slot.startswith("clinical_mood_"):
            if any(
                marker in compact
                for marker in ["影响", "吃饭", "睡觉", "出门", "做事", "家务"]
            ):
                return
        elif state.pending_slot == "help_triage":
            explicit_topic_redirect = (
                analysis.focus_reason
                in {"contrast_marker", "explicit_correction"}
                and bool(AgentAdapter._mentioned_topics(focus))
            )
            if not explicit_topic_redirect:
                return
        elif state.pending_slot in {
            "safety_followup",
            "support_preference",
            "alliance_repair",
            "acute_illness_sleep",
            "general_medical_followup",
        }:
            return
        professional = AgentAdapter._professional_keyword_intent(focus)
        mentioned = AgentAdapter._mentioned_topics(focus)
        target_topic = (
            PROFESSIONAL_PARENT_TOPICS.get(professional)
            if professional
            else (mentioned[0] if mentioned else "")
        )
        if target_topic and target_topic != state.pending_topic:
            state.pending_slot = None
            state.pending_topic = None

    def _intent_prediction(self, text: str, mode: str = "interview") -> dict | None:
        normalized = re.sub(r"\s+", "", text)
        cache_key = f"{mode}:{normalized}"
        if cache_key in self._intent_cache:
            return self._intent_cache[cache_key]
        try:
            from elderly_depression.dialogue_intent import predict_intent

            prediction = predict_intent(text, mode=mode)
        except Exception:
            prediction = None
        self._intent_cache[cache_key] = prediction
        if len(self._intent_cache) > 256:
            self._intent_cache.pop(next(iter(self._intent_cache)))
        return prediction

    @staticmethod
    def _prediction_has_lexical_support(
        text: str,
        prediction: dict,
        mode: str,
    ) -> bool:
        intent = str(prediction.get("intent") or "")
        topic = str(prediction.get("topic") or "")
        if mode == "companion":
            keywords = COMPANION_KEYWORDS.get(intent, [])
        elif intent in PROFESSIONAL_KEYWORDS:
            keywords = PROFESSIONAL_KEYWORDS[intent]
        else:
            keywords = TOPIC_MAP.get(topic or intent, [])
        return bool(keywords) and has_any_unnegated_keyword(
            re.sub(r"\s+", "", text),
            keywords,
        )

    def _handle_alliance_repair(
        self,
        state: InterviewState,
        text: str,
    ) -> str | None:
        compact = re.sub(r"\s+", "", text)
        if any(
            phrase in compact
            for phrase in ["换个话题", "换一个话题", "聊点别的"]
        ):
            return None
        if not any(phrase in compact for phrase in BOT_DISSATISFACTION_PHRASES):
            return None
        state.alliance_repair_count += 1
        if any(
            phrase in compact
            for phrase in ["别问了", "不要一直问", "不想回答", "不想说这个"]
        ):
            state.last_alliance_repair = "boundary"
            state.pending_slot = "alliance_repair"
            state.pending_topic = state.current_topic
            return (
                "好，这一题不问了，您有权利停下来。"
                "我们可以换个轻松话题，或者先安静一会儿。您想怎么来都可以。"
            )
        if any(
            phrase in compact
            for phrase in ["太机械", "太人机", "像机器人", "太啰嗦"]
        ):
            state.last_alliance_repair = "style"
            state.pending_slot = "alliance_repair"
            state.pending_topic = state.current_topic
            return (
                "抱歉，刚才说得太绕，让您觉得不像在听您说话。"
                "我会说短一点，也不急着追问。您想接着聊刚才的事，还是先换轻松话题？"
            )
        state.last_alliance_repair = "misunderstanding"
        state.pending_slot = "alliance_repair"
        state.pending_topic = state.current_topic
        previous = re.sub(r"\s+", "", state.previous_focus_text or "")
        previous_is_meta = (
            not previous
            or previous in {"您刚才说的话", compact}
            or any(
                phrase in previous
                for phrase in BOT_DISSATISFACTION_PHRASES
            )
        )
        if previous_is_meta:
            return (
                "是我刚才没接准，不是您表达得不好。"
                "您可以直接说现在最想聊哪件事，我按您的新重点来；"
                "也可以先换个话题。"
            )
        return (
            f"是我刚才没接准，不是您表达得不好。您刚才的重点是“{previous}”。"
            "我会按这个继续。您愿意先接着说，还是换个话题？"
        )

    @staticmethod
    def _handle_help_request(
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
    ) -> str | None:
        compact = re.sub(r"\s+", "", text)
        if _is_general_psychological_question(text, analysis):
            return None
        if not any(phrase in compact for phrase in HELP_REQUEST_PATTERNS):
            return None
        state.pending_slot = "help_triage"
        state.pending_topic = state.current_topic
        return (
            "您愿意主动求助很重要。我们先只处理眼前最急的一件事："
            "现在最需要帮助的是自身安全、身体急症，还是情绪和生活问题？"
        )

    @staticmethod
    def _third_party_safety_reply(
        relation: str,
        text: str,
        *,
        is_followup: bool = False,
    ) -> str:
        compact = re.sub(r"\s+", "", text)
        safe_now = any(
            term in compact
            for term in ["现在安全", "已经安全", "安全了", "有人陪着", "有人守着"]
        )
        if is_followup:
            if any(
                term in compact
                for term in ["暴力", "伤害家人", "伤害了家人", "杀人", "让父母去死"]
            ):
                status = (
                    "听到目前已经有人陪着，我先松一口气，但风险期还没有过去。"
                    if safe_now
                    else "您补充的情况说明冲突仍可能升级，先不要单独处理。"
                )
                return (
                    "我已经把您补充的情况记下了。"
                    f"{status}"
                    "请让另一位成年家人一起在场，移开刀具、棍棒等可能伤人的物品，"
                    "暂时停止争执；如果已经有人受伤、正在动手或无法保证安全，立即拨打 120 或 110。"
                    "接下来几个小时，谁能和您一起守着对方？"
                )
            status = (
                "听到现在已经有人陪着，这一步很重要。"
                if safe_now
                else "孩子仍需要有人持续陪着，不能只靠口头保证。"
            )
            return (
                "我已经把您补充的情况记下了。"
                f"{status}"
                "请继续把药物、利器和其他可能伤害自己的物品移开，并联系医生或心理援助热线 12356；"
                "如果孩子失联、已经伤害自己或您无法保证安全，立即拨打 120 或 110。"
                "接下来 24 小时，谁可以和孩子待在一起？"
            )
        if any(
            term in compact
            for term in ["暴力", "伤害家人", "伤害了家人", "杀人", "让父母去死"]
        ):
            return (
                f"听到您说{relation}出现伤害自己或他人的表达，这需要按安全事件处理。"
                f"请先确认{relation}和身边的人现在是否安全，移开可能伤人的物品，"
                "并马上联系家人、医生或急救；如果危险正在发生，请立即拨打 120 或 110。"
                f"{relation}现在安全吗？"
            )
        return (
            f"听到您说{relation}有伤害自己的想法，我很担心，这需要认真对待。"
            f"请先陪着{relation}，确认对方现在是否安全，移开可能伤害自己的物品，"
            "并马上联系家人、医生或心理援助热线 12356；如果危险正在发生，请立即拨打 120 或 110。"
            f"{relation}现在安全吗？"
        )

    def _handle_complex_psychosocial_detail(
        self,
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
        mode: str,
    ) -> str | None:
        context_text = re.sub(
            r"\s+",
            "",
            f"{state.previous_focus_text}\n{text}\n{analysis.focus_text}",
        )
        if state.pending_slot in {
            "safety_followup",
            "clinical_red_flag",
            "general_medical_followup",
        }:
            return None
        if any(
            phrase in analysis.focus_text
            for phrase in ["说不清", "没想好", "理一理", "最要紧的一点"]
        ):
            return None
        priority_reply = (
            _priority_psychosocial_reply(
                context_text,
                is_continuation=state.turn_count > 1,
            )
            if mode == "interview"
            and not self._professional_keyword_intent(text)
            else None
        )
        if priority_reply:
            priority_topic = _priority_psychosocial_topic(context_text)
            if priority_topic:
                state.current_topic = priority_topic
                state.pending_topic = priority_topic
                state.pending_slot = f"core_{priority_topic}"
            return priority_reply

        existential_terms = [
            "我在哪",
            "寻找什么",
            "渴望什么",
            "往何处去",
            "自己是谁",
            "不知道自己是谁",
            "活着的意义",
        ]
        if any(term in context_text for term in existential_terms):
            return (
                "听起来您现在追问的不只是一个具体问题，"
                "而是对自己是谁、要往哪里去产生了很深的困惑。"
                "这种感受值得慢慢梳理，可以先记录最近一次出现这种想法的情境和感受。"
                "最近一次这种想法最强烈，是在独处、和人相处，还是想到未来时？"
            )

        repetitive_behavior_terms = [
            "过度关注",
            "控制不住",
            "停不下来",
            "反复检查",
            "重复某些行为",
            "反复做",
            "冲动",
            "强迫",
        ]
        if any(term in context_text for term in repetitive_behavior_terms):
            return (
                "听起来这些反复出现的想法或行为已经占用了不少注意力，"
                "也会让人担心自己是不是失控。仅凭聊天不能判断是不是精神疾病，"
                "更值得先记录发生前的情境、持续多久以及对生活的影响。"
                "它目前更困扰您的是控制不住，还是已经影响学习、工作或睡眠？"
            )

        roommate_context = any(
            term in context_text for term in ["舍友", "室友", "宿舍"]
        )
        if roommate_context and any(
            term in context_text
            for term in ["吵架", "尴尬", "避开", "孤立", "脾气", "相处", "关系"]
        ):
            return (
                "听起来宿舍里的冲突已经从一件具体的事，变成了持续相处的压力和被孤立感。"
                "先不用急着一次修复关系，可以把最近一次冲突、您希望对方改变的一点，"
                "以及自己需要承担的边界分别写清楚。"
                "现在最困扰您的是沟通尴尬、被孤立的感觉，还是宿舍规则一直说不清？"
            )

        co_parenting_context = any(
            term in context_text for term in ["妻子", "丈夫", "爱人", "伴侣"]
        ) and any(
            term in context_text
            for term in ["孩子", "吵孩子", "教育", "管教", "劝也不听", "恶性循环"]
        )
        if co_parenting_context:
            return (
                "听起来您夹在伴侣和孩子的冲突之间，既担心孩子受影响，"
                "又很难改变伴侣的管教方式。先尽量避免在孩子面前继续争执，"
                "等情绪降下来后只讨论一条双方都能执行的教育规则。"
                "现在最需要先处理的是伴侣的情绪、孩子的反应，还是大人之间规则不一致？"
            )
        return None

    def _handle_general_psychological_question(
        self,
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
        mode: str,
    ) -> str | None:
        if state.pending_slot == "safety_followup" or (
            state.safety_flagged
            and state.last_route
            in {"safety_rule", "third_party_safety", "clinical_red_flag"}
        ):
            return None
        compact = re.sub(r"\s+", "", analysis.focus_text or text)
        is_continuation = (
            state.turn_count > 1
            and state.last_route
            in {
                "general_psychological_question",
                "general_psychological_continuation",
                "complex_psychosocial_detail",
            }
            and not state.pending_slot
            and len(compact) >= 8
            and not _third_party_risk_relation(text)
            and not has_any_unnegated_keyword(compact, SAFETY_WORDS)
            and not (
                analysis.focus_reason
                in {"contrast_marker", "explicit_correction"}
                and AgentAdapter._mentioned_topics(compact)
            )
        )
        if (
            not _is_general_psychological_question(text, analysis)
            and not is_continuation
        ):
            return None
        professional_intent = self._professional_keyword_intent(text)
        caregiving_transition = any(
            term in text for term in CAREGIVING_TRANSITION_TERMS
        )
        if professional_intent and not caregiving_transition:
            return None
        context_text = re.sub(
            r"\s+",
            "",
            f"{state.previous_focus_text}\n{text}\n{compact}",
        )
        state.pending_slot = None
        state.pending_topic = None
        priority_reply = (
            _priority_psychosocial_reply(
                context_text,
                is_continuation=is_continuation,
            )
            if mode == "interview"
            and not self._professional_keyword_intent(text)
            else None
        )
        if priority_reply:
            priority_topic = _priority_psychosocial_topic(context_text)
            if priority_topic:
                state.current_topic = priority_topic
                state.pending_topic = priority_topic
                state.pending_slot = f"core_{priority_topic}"
            return priority_reply
        trauma_terms = [
            "家暴",
            "虐待",
            "童年",
            "恨之入骨",
            "无法自拔",
            "创伤",
        ]
        comparison_terms = [
            "别人家的孩子",
            "别人比我",
            "拿我和",
            "和我比",
            "跟我比",
            "比较我",
            "家长",
        ]
        parent_identity_terms = [
            "有了孩子之后",
            "丢了自己",
            "当妈妈",
            "做妈妈",
            "当爸爸",
            "做爸爸",
        ]
        identity_terms = ["无性恋", "性取向", "我是谁", "如何确定自己", "怎么确定自己"]
        anxiety_terms = ["别人在看我", "害怕别人", "总觉得别人", "社恐", "紧张"]
        if is_continuation and any(
            phrase in compact
            for phrase in ["说不清", "没想好", "理一理", "最要紧的一点"]
        ):
            return (
                "不用急着一次说完整，我们先抓住最明显的一点。"
                "最近一次这种紧张或低落，是在和人相处、独处，还是遇到具体事情时出现？"
            )
        existential_terms = [
            "我在哪",
            "寻找什么",
            "渴望什么",
            "往何处去",
            "自己是谁",
            "不知道自己是谁",
            "活着的意义",
        ]
        if any(term in context_text for term in existential_terms):
            return (
                "听起来您现在追问的不只是一个具体问题，"
                "而是对自己是谁、要往哪里去产生了很深的困惑。"
                "这种感受值得慢慢梳理。"
                "最近一次这种想法最强烈，是在独处、和人相处，还是想到未来时？"
            )
        repetitive_behavior_terms = [
            "过度关注",
            "控制不住",
            "停不下来",
            "反复检查",
            "重复某些行为",
            "反复做",
            "冲动",
            "强迫",
        ]
        if any(term in context_text for term in repetitive_behavior_terms):
            return (
                "听起来这些反复出现的想法或行为已经占用了不少注意力，"
                "也会让人担心自己是不是失控。仅凭聊天不能判断是不是精神疾病，"
                "更值得先记录发生前的情境、持续多久以及对生活的影响。"
                "它目前更困扰您的是控制不住，还是已经影响学习、工作或睡眠？"
            )
        roommate_context = any(
            term in context_text for term in ["舍友", "室友", "宿舍"]
        )
        if roommate_context and any(
            term in context_text
            for term in ["吵架", "尴尬", "避开", "孤立", "脾气", "相处", "关系"]
        ):
            return (
                "听起来宿舍里的冲突已经从一件具体的事，变成了持续相处的压力和被孤立感。"
                "先不用急着一次修复关系，可以把最近一次冲突、您希望对方改变的一点，"
                "以及自己需要承担的边界分别写清楚。"
                "现在最困扰您的是沟通尴尬、被孤立的感觉，还是宿舍规则一直说不清？"
            )
        co_parenting_context = any(
            term in context_text for term in ["妻子", "丈夫", "爱人", "伴侣"]
        ) and any(
            term in context_text
            for term in ["孩子", "吵孩子", "教育", "管教", "劝也不听", "恶性循环"]
        )
        if co_parenting_context:
            return (
                "听起来您夹在伴侣和孩子的冲突之间，既担心孩子受影响，"
                "又很难改变伴侣的管教方式。先尽量避免在孩子面前继续争执，"
                "等情绪降下来后只讨论一条双方都能执行的教育规则。"
                "现在最需要先处理的是伴侣的情绪、孩子的反应，还是大人之间规则不一致？"
            )
        work_context = any(
            term in context_text
            for term in [
                "工作",
                "上班",
                "单位",
                "职场",
                "被辞退",
                "换工作",
                "同事",
                "领导",
                "招聘",
            ]
        )
        work_load = any(
            term in context_text
            for term in [
                "压力",
                "压抑",
                "做不好",
                "没有方法",
                "不知道怎么做",
                "反应慢",
                "辞退",
                "频繁换",
                "没胃口",
                "拒绝社交",
            ]
        )
        if work_context and work_load:
            if any(
                term in context_text
                for term in ["反应慢", "认知", "记不住", "注意力", "学不会"]
            ):
                if is_continuation:
                    return (
                        "听起来这些补充说明，最让您受挫的不只是一次工作没做好，"
                        "而是从小到大都怀疑自己理解慢、不会判断，也担心双相障碍后认知变化更明显。"
                        "可以分别记录三段时间：学生时期、双相障碍明显加重后、最近工作中，"
                        "每一项都写“具体任务、哪里卡住、别人如何提示后才完成”，"
                        "这些比笼统说反应慢更有助于医生或职业辅导人员判断。"
                        "三段经历里，哪一段的变化最明显？"
                    )
                return (
                    "听起来您反复因为工作方法、反应速度和被辞退受挫，这不只是“懒”或不够努力，"
                    "长期失败经历本身也会削弱信心。"
                    "可以先把一项工作拆成“接到任务、确认要求、分步骤完成、请人复核”四步，"
                    "每天只记录最卡住的一步；如果这种困难从学生时期就持续存在，"
                    "或曾随双相障碍明显加重，建议带着这些记录做认知与职业能力评估。"
                    "现在最卡住的是听不懂要求，还是知道要求却排不出步骤？"
                )
            return (
                "听下来，您在不同环境里会切换成两种状态：工作时紧绷、沉默，"
                "可能连胃口和社交都受影响，回家后又非常耗竭。频繁换工作未必只是能力问题，"
                "也可能是长期压力和适应成本累积。"
                "可以先连续一周记录“任务、当时压力、身体反应、最想逃避的环节”，"
                "再判断问题主要来自岗位要求、人际环境，还是情绪状态。"
                "哪一类工作场景最容易让您出现这种反差？"
            )
        message_context = any(
            term in context_text
            for term in [
                "不回消息",
                "不被回复",
                "没有回复",
                "消息",
                "回复",
            ]
        )
        rumination_context = any(
            term in context_text
            for term in [
                "总想着",
                "忍不住想",
                "不能专心",
            ]
        )
        if message_context and rumination_context:
            if is_continuation:
                return (
                    "听起来您不是不知道该怎么做，而是越压着自己别想，越会反复查看和猜测。"
                    "可以把等待拆成两段：先只确认一次消息是否送达，再给自己十五分钟做一件具体任务，"
                    "结束前不重复查看；等情绪降下来，再决定要不要沟通。"
                    "您现在更难受的是对方的沉默，还是自己停不下来地反复想？"
                )
            return (
                "听起来等不到回复时，大脑很容易反复猜对方为什么不回。"
                "这不代表您太脆弱，而是不确定感一直没结束，确实会让人很难专心。"
                "可以先只发一次清楚的消息，再给自己设一个等待时段；"
                "到点仍未回复，就把注意力转到一件十分钟能完成的事情上，"
                "暂时停止反复查看。"
                "这件事更影响您的是关系里的不安，还是已经妨碍学习和工作？"
            )
        relationship_context = any(
            term in context_text for term in PSYCHOSOCIAL_RELATION_SUBJECTS
        )
        betrayal_context = relationship_context and any(
            term in context_text
            for term in [
                "已经结婚",
                "他已婚",
                "结婚证",
                "藕断丝连",
                "欺骗",
                "骗我",
                "小三",
            ]
        )
        if betrayal_context:
            if is_continuation:
                return (
                    "听起来这些细节让您更清楚，问题不只是“要不要放下”，"
                    "而是对方隐瞒婚姻后仍要求保持联系，持续打乱您的边界。"
                    "先停止在情绪最强烈时做决定，可以写下三条不能接受的行为，"
                    "并让一位可信任的人知道您正在断开这段联系；"
                    "如果对方继续纠缠或威胁，保留证据并寻求家人、朋友或专业支持。"
                    "现在最难做到的是停止联系，还是处理被骗后的自责和愤怒？"
                )
            return (
                "听起来您发现对方隐瞒婚姻后仍要求保持联系，这不仅是感情取舍，"
                "也是一次明确的信任伤害和边界侵犯。"
                "您仍然想联系他，并不说明您不够清醒，长期依恋和不甘心会让判断反复。"
                "可以先设一条最低边界：不在深夜联系、不单独见面，并把结婚证和威胁性话语留证；"
                "再请一位可信任的人陪您执行一段时间。"
                "您现在更想先处理断联，还是处理被骗后的愤怒和自责？"
            )
        if any(term in context_text for term in trauma_terms):
            opener = _pick_reply_variant(
                [
                    "长期生活在争吵、暴力和伤害里，会留下很深的愤怒和警觉，这不是您太敏感。",
                    "这些反复出现的痛苦记忆会消耗人，也确实很难靠一句“放下”就消失。",
                    "被亲近的人长期伤害后，愤怒和防备往往是在保护自己。",
                ],
                context_text,
                f"trauma:{mode}:{state.turn_count}",
            )
            action = "可以先确认自己现在是否安全，并把最影响当下生活的一两件事写下来。"
            question = _pick_question_variant(
                [
                    "您现在更想先处理持续出现的愤怒，还是它给当下生活带来的影响？",
                    "最近哪一次回忆最强烈地影响了您现在的状态？",
                ],
                context_text,
                f"trauma-question:{mode}:{state.turn_count}",
                state,
            )
            return f"听起来{opener}{action}{question}"
        if any(term in context_text for term in comparison_terms):
            opener = _pick_reply_variant(
                [
                    "被拿来和别人比较，确实容易让人委屈，也会怀疑自己是不是不够好。",
                    "总被放在比较里，心里会不好受，也容易觉得自己不被看见。",
                    "亲近的人反复比较，确实会让人感到压力和委屈。",
                ],
                context_text,
                f"comparison:{mode}:{state.turn_count}",
            )
            question = _pick_question_variant(
                [
                    "您最希望先厘清的是对方为什么这样说，还是这件事对您自己的影响？",
                    "最近哪一次比较最让您难受，当时对方具体说了什么？",
                    "这件事最让您卡住的是委屈，还是开始怀疑自己的价值？",
                ],
                context_text,
                f"comparison-question:{mode}:{state.turn_count}",
                state,
            )
            action = _pick_reply_variant(
                [
                    "可以先记下对方具体说了什么，以及您听完后的第一反应。",
                    "可以先把事实和您对自己的评价分开写。",
                ],
                context_text,
                f"comparison-action:{mode}:{state.turn_count}",
            )
            return f"听起来{opener}{action}{question}"
        if any(term in context_text for term in parent_identity_terms):
            opener = _pick_reply_variant(
                [
                    "有了孩子以后，生活重心很容易被全部占满，觉得自己被忽略也很常见。",
                    "照顾孩子和保留自我并不冲突，但长期没有自己的空间会很消耗。",
                ],
                context_text,
                f"parent-identity:{mode}:{state.turn_count}",
            )
            action = _pick_reply_variant(
                [
                    "可以先每天留出十分钟做只属于自己的事，并让家人知道您也需要一点支持。",
                    "可以先把一天里最耗神的照料任务列出来，再找一项请家人分担。",
                ],
                context_text,
                f"parent-identity-action:{mode}:{state.turn_count}",
            )
            question = _pick_question_variant(
                [
                    "最近哪一件照顾孩子的事最让您觉得失去了自己？",
                    "一天里哪个时段最容易让您觉得完全没有自己的空间？",
                    "您最希望家人先替您分担哪一件照护任务？",
                ],
                context_text,
                f"parent-identity-question:{mode}:{state.turn_count}",
                state,
            )
            return f"听起来{opener}{action}{question}"
        if any(term in context_text for term in CAREGIVING_TRANSITION_TERMS):
            opener = _pick_reply_variant(
                [
                    "孩子从老人照护切回父母的小家庭，生活节奏和管教方式突然变化，不适应很常见，您夹在中间也会累。",
                    "隔代照护和小家庭的规则不一致时，孩子会用闹情绪来抵抗变化，这并不等于她故意针对您。",
                    "照护方式突然切换，孩子需要适应，父母也需要重新建立规则，这段时间确实不容易。",
                ],
                context_text,
                f"caregiving-transition:{mode}:{state.turn_count}",
            )
            action = _pick_reply_variant(
                [
                    "可以先保留一两项孩子在爷爷奶奶家熟悉的习惯，再逐步增加小家庭的规则，不要一天把所有事情都改掉。",
                    "可以先和老人约定一致的作息和管教底线，再由父母稳定执行，避免孩子在不同规则之间来回试探。",
                ],
                context_text,
                f"caregiving-transition-action:{mode}:{state.turn_count}",
            )
            question = _pick_question_variant(
                [
                    "现在最明显的是吃饭、睡觉，还是和父母相处时的不适应？",
                    "孩子最抗拒的是哪一条家庭规则？",
                    "目前主要由谁负责孩子的日常照顾和管教？",
                ],
                context_text,
                f"caregiving-transition-question:{mode}:{state.turn_count}",
                state,
            )
            return f"听起来{opener}{action}{question}"
        child_subject = any(
            term in context_text for term in ["孩子", "女儿", "儿子"]
        )
        child_meaninglessness = any(
            term in context_text for term in CHILD_MEANINGLESSNESS_TERMS
        ) or (
            child_subject
            and any(
                term in context_text
                for term in [
                    "没劲",
                    "没意思",
                    "不想动",
                    "没动力",
                    "活着的价值",
                    "不知道怎么办",
                ]
            )
        )
        if child_meaninglessness:
            if is_continuation:
                return (
                    "听起来这些补充说明，孩子更像是在新鲜感过去后缺少能持续投入的事情，"
                    "同时消费不断升级，让父母越来越无力。"
                    "先别用更大金额的奖励去换情绪，可以和孩子一起定一个小计划："
                    "每天安排一项不靠花钱、能完成的活动，并把每周消费额度说清楚，"
                    "观察孩子完成后的感受和睡眠、上学状态。"
                    "现在最困难的是孩子不愿参与安排，还是父母很难坚持统一规则？"
                )
            return (
                "孩子反复说没劲，原来喜欢的事也提不起兴趣，家长会担心又无力，这很正常。"
                "先别急着用新的游戏或买东西去调动情绪，可以陪孩子每天完成一件低负担、能完成的小事，"
                "同时观察睡眠、吃饭、上学和见朋友有没有一起受影响。"
                "如果持续两周以上，或已经影响学习和日常功能，建议做专业评估。"
                "最近这些变化主要出现在家里空闲时，还是学校和朋友相处也受影响？"
            )
        if "朋友" in context_text and not any(
            term in context_text
            for term in [
                "男朋友",
                "女朋友",
                "男友",
                "女友",
                "对象",
                "伴侣",
            ]
        ):
            opener = _pick_reply_variant(
                [
                    "朋友之间的边界和期待不同，确实会让人不知道怎么拿捏。",
                    "在朋友关系里总顾着别人，久了会委屈，也会消耗自己。",
                    "想维持关系又不想委屈自己，这种拉扯确实很累。",
                ],
                context_text,
                f"friend:{mode}:{state.turn_count}",
            )
            question = _pick_question_variant(
                [
                    "最近哪一次相处最让您不舒服？",
                    "您更想先谈自己的边界，还是对方让您失望的那件事？",
                    "这段关系里，您最希望对方改变的是什么？",
                ],
                context_text,
                f"friend-question:{mode}:{state.turn_count}",
                state,
            )
            action = _pick_reply_variant(
                [
                    "可以先写清自己能接受的边界，以及下一次准备怎么回应。",
                    "可以先用一句不带指责的话说出自己的感受。",
                ],
                context_text,
                f"friend-action:{mode}:{state.turn_count}",
            )
            return f"听起来{opener}{action}{question}"
        if any(
            term in context_text for term in PSYCHOSOCIAL_RELATION_SUBJECTS
        ) and any(
            term in context_text for term in PSYCHOSOCIAL_RELATION_CONTEXT
        ):
            if is_continuation:
                return (
                    "听起来您补充后，最卡住的是明明在乎对方，却一开口就变成冲突，"
                    "事后又反复自责和猜测。"
                    "可以先把最近一次争执拆成三句话：我当时在意什么、我实际说了什么、"
                    "我希望对方下次怎样回应；沟通时一次只谈一件事，避免把所有旧账一起翻出来。"
                    "您最想先修复的是和谁的这段关系？"
                )
            opener = _pick_reply_variant(
                [
                    "关系里的边界、权力和期待不清楚时，人很容易反复判断对方的意思。",
                    "亲近关系里一旦期待不一致，就会让人反复猜测，也确实很耗神。",
                    "这段关系让您放不下，通常不只是某一句话，而是背后的不确定感。",
                ],
                context_text,
                f"relationship:{mode}:{state.turn_count}",
            )
            question = _pick_question_variant(
                [
                    "您最想先确认的是对方哪些具体表现？",
                    "最近哪一次互动最让您反复琢磨？",
                    "您更想先理清对方的态度，还是自己的边界？",
                ],
                context_text,
                f"relationship-question:{mode}:{state.turn_count}",
                state,
            )
            action = _pick_reply_variant(
                [
                    "可以先写下一句不带指责的“我感到……，我希望……”，再选情绪平稳的时候沟通。",
                    "可以在开口前先写下事实、感受和一个具体请求，用不带指责的话说出来。",
                ],
                context_text,
                f"relationship-action:{mode}:{state.turn_count}",
            )
            return f"听起来{opener}{action}{question}"
        if any(term in context_text for term in identity_terms):
            opener = _pick_reply_variant(
                [
                    "性取向和自我认同通常要看长期感受，不能凭一句话下结论。",
                    "对自我认同感到不确定很常见，不需要急着给自己贴上标签。",
                    "理解自己的吸引和亲密需求需要时间，反复想也很正常。",
                ],
                context_text,
                f"identity:{mode}:{state.turn_count}",
            )
            question = _pick_question_variant(
                [
                    "您更想先梳理过去的经历，还是现在的不确定感？",
                    "您最希望先弄清的是吸引体验、亲密需求，还是身份标签？",
                    "最近是什么事情让您开始认真考虑这个问题？",
                ],
                context_text,
                f"identity-question:{mode}:{state.turn_count}",
                state,
            )
            action = _pick_reply_variant(
                [
                    "可以先记录不同阶段的吸引、亲密需求和舒适感，不急着贴标签。",
                    "可以先观察哪些关系让您感到安全和自然。",
                ],
                context_text,
                f"identity-action:{mode}:{state.turn_count}",
            )
            return f"听起来{opener}{action}{question}"
        if any(term in context_text for term in anxiety_terms):
            opener = _pick_reply_variant(
                [
                    "总觉得别人注意自己时，注意力会更紧张，也更难自然放松。",
                    "被注视感会让人紧绷，甚至开始回避原本能做的事。",
                    "这种担心不是矫情，它会真实地消耗注意力和安全感。",
                ],
                context_text,
                f"social-anxiety:{mode}:{state.turn_count}",
            )
            question = _pick_question_variant(
                [
                    "这种情况通常在哪些场合最明显？",
                    "最近哪一次让您最强烈地觉得别人都在看您？",
                    "紧张出现时，您通常能继续待在那里，还是会想马上离开？",
                ],
                context_text,
                f"social-anxiety-question:{mode}:{state.turn_count}",
                state,
            )
            action = _pick_reply_variant(
                [
                    "可以先把最紧张的场合、身体反应和回避动作记下来。",
                    "可以先从停留几分钟开始，不要求自己一次就完全不紧张。",
                ],
                context_text,
                f"social-anxiety-action:{mode}:{state.turn_count}",
            )
            return f"听起来{opener}{action}{question}"
        opener = _pick_reply_variant(
            [
                "这件事会让您反复琢磨，说明它对您确实很重要。",
                "这件事听起来已经占用了不少心思，确实不容易放下。",
                "您不是随便问问，这件事背后应该有真实的压力和困扰。",
                "这份困扰持续存在时，人会很累，也需要把最卡住的一点说清楚。",
            ],
            context_text,
            f"general:{mode}:{state.turn_count}",
        )
        if mode == "companion":
            question = _pick_question_variant(
                [
                    "您愿意先从最近一次发生时的具体情况说起吗？",
                    "您更想先说说发生了什么，还是当时的感受？",
                    "这件事里，最让您放不下的是哪一刻？",
                ],
                context_text,
                f"general-companion-question:{mode}:{state.turn_count}",
                state,
            )
            action = _pick_reply_variant(
                [
                    "可以先从写下具体场景开始，不用一次想清全部。",
                    "可以先找一位信任的人说一句“我最近有件事想不通”。",
                ],
                context_text,
                f"general-companion-action:{mode}:{state.turn_count}",
            )
            return f"听起来{opener}{action}{question}"
        question = _pick_question_variant(
            [
                "您最希望先讲清楚的是发生了什么，还是当时最难受的感受？",
                "这件事目前最影响您的是情绪、关系，还是日常状态？",
                "您希望我先听您完整说说，还是一起理出一个下一步？",
            ],
            context_text,
            f"general-interview-question:{mode}:{state.turn_count}",
            state,
        )
        action = _pick_reply_variant(
            [
                "可以先从最小的一步开始：写下具体场景，或联系一位可信任的人。",
                "可以先把最影响生活的一点记下来，再决定下一步。",
            ],
            context_text,
            f"general-interview-action:{mode}:{state.turn_count}",
        )
        return f"听起来{opener}{action}{question}"

    def _handle_help_triage(
        self,
        state: InterviewState,
        text: str,
    ) -> str:
        compact = re.sub(r"\s+", "", text)
        state.pending_slot = None
        state.pending_topic = None
        if any(
            phrase in compact
            for phrase in ["安全", "想死", "伤害自己", "不想活", "活不下去"]
        ):
            state.safety_flagged = True
            state.pending_slot = "safety_followup"
            state.pending_topic = "safety"
            state.safety_plan_status = "checking"
            return SAFETY_REPLY
        if any(
            phrase in compact
            for phrase in [
                "胸痛",
                "喘不上气",
                "呼吸困难",
                "晕倒",
                "意识不清",
                "大出血",
                "身体急症",
            ]
        ):
            return (
                "这可能是需要立即处理的急症。请马上拨打 120，"
                "不要独自驾车，并让身边的人陪着您等待急救。"
            )
        if any(
            phrase in compact
            for phrase in ["身体", "疼", "头晕", "不舒服", "没力气"]
        ):
            return (
                "身体不舒服时先把安全放在第一位。请告诉我最明显的症状和开始时间；"
                "如果出现胸痛、呼吸困难、晕倒或意识变化，请立即拨打 120。"
            )
        return (
            "好，我们先把问题缩小到一个现在能做的动作："
            "给一位信任的人发消息或打电话，只说“我现在需要有人陪我说几句”，不必一次解释清楚。"
            "如果您愿意，再告诉我现在最压心的是哪件事。"
        )

    def _handle_support_preference(
        self,
        state: InterviewState,
        text: str,
    ) -> str | None:
        compact = re.sub(r"\s+", "", text)
        if any(
            word in compact
            for word in ["听我", "听您", "陪我说", "先听", "只想说"]
        ):
            preference = "listen"
        elif any(
            word in compact
            for word in ["想办法", "建议", "怎么做", "办法"]
        ):
            preference = "action"
        elif any(word in compact for word in ["都行", "都要", "一起", "都需要"]):
            preference = "both"
        elif any(word in compact for word in ["不知道", "随便", "说不清"]):
            preference = "listen"
        else:
            state.pending_slot = None
            state.pending_topic = None
            return None
        state.support_preference = preference
        state.pending_slot = None
        state.pending_topic = None
        if preference == "listen":
            return (
                "好，我先不急着给建议。您从最想说的地方开始，"
                "我在这儿听着，不打断您。"
            )
        topic = {
            "negative_event": "mood",
            "loneliness": "social",
            "dignity": "negative_cognition",
        }.get(state.support_preference_topic, state.current_topic)
        action = {
            "social": (
                "好，我们一起找个今天能做到的办法：给最信任的人发一句"
                "“想聊几句”，或者约熟悉的邻居走十分钟。"
                "您更愿意先从哪一步开始，先发消息还是先打电话？"
            ),
            "mood": (
                "好，我们先挑一件今天能完成的小事：把最烦的那一点写下来，"
                "或者给可信的人发句话。不用一次把整件事解决。"
                "您更愿意先写下来，还是先联系一个人？"
            ),
            "negative_cognition": (
                "好，先别一个人反复想。今天可以找一位家人或老朋友，"
                "只说一句“最近我总觉得自己成了负担”，让对方先陪您聊几分钟。"
                "您更愿意找谁说？"
            ),
        }.get(
            topic,
            "好，我们先选一件十分钟内能完成的小事：联系一个信任的人，"
            "或者把最困扰的一点写下来。您更愿意先做哪一个？",
        )
        if preference == "both":
            return (
                "好，我先接住您的感受，再陪您一起想办法。"
                f"{action}"
            )
        return action

    @staticmethod
    def _handle_general_medical(
        state: InterviewState,
        text: str,
    ) -> str | None:
        compact = re.sub(r"\s+", "", text)
        psychosocial_priority = any(
            term in compact for term in CAREGIVING_TRANSITION_TERMS
        ) or (
            any(term in compact for term in PSYCHOSOCIAL_RELATION_SUBJECTS)
            and any(
                term in compact for term in PSYCHOSOCIAL_RELATION_CONTEXT
            )
        )
        if psychosocial_priority:
            return None
        psychosocial_context = any(
            term in compact
            for term in [
                "交际",
                "社交",
                "不敢说话",
                "不会交流",
                "尬聊",
                "学校",
                "成绩",
                "作业",
                "考试",
                "升学",
                "浑浑噩噩",
                "生活没劲",
                "每天过一天是一天",
            ]
        )
        acute_medical_context = any(
            term in compact
            for term in [
                "胸痛",
                "呼吸困难",
                "晕倒",
                "昏迷",
                "持续呕吐",
                "突然看不清",
                "突然听不见",
            ]
        )
        if psychosocial_context and not acute_medical_context:
            return None
        try:
            from elderly_depression.dialogue_knowledge import (
                find_general_medical_guidance,
            )

            matches = find_general_medical_guidance(text, max_results=1)
        except Exception:
            matches = []
        if not matches:
            return None
        item = matches[0]
        if (
            item.get("id") == "general-respiratory"
            and any(marker in compact for marker in ["心里", "被压", "似的", "感觉"])
            and not any(
                marker in compact
                for marker in ["咳嗽", "发热", "发烧", "痰", "感冒", "鼻塞"]
            )
        ):
            return None
        state.general_medical_id = str(item["id"])
        state.general_medical_title = str(item["title"])
        question = str(item.get("question") or "")
        state.general_medical_question = question
        state.current_topic = "somatic"
        state.pending_slot = "general_medical_followup"
        state.pending_topic = "somatic"
        if any(term in compact for term in ["血压", "血糖", "糖尿病", "高血压"]):
            if "慢病管理" not in state.risk_cues:
                state.risk_cues.append("慢病管理")
        response = (
            f"{item['validation']} {item['action']} {item['escalation']}"
        )
        return f"{response} {question}".strip()

    def _handle_general_medical_followup(
        self,
        state: InterviewState,
        text: str,
    ) -> str | None:
        compact = re.sub(r"\s+", "", text)
        if self._mentioned_topics(text) or self._professional_keyword_intent(text):
            state.pending_slot = None
            state.general_medical_title = ""
            state.general_medical_id = ""
            state.general_medical_question = ""
            return None
        state.pending_slot = None
        state.general_medical_id = ""
        state.general_medical_title = ""
        state.general_medical_question = ""
        return (
            "这些信息我记下了。先按前面说的记录症状和数值；"
            "如果出现胸痛、呼吸困难、意识变化、晕厥、便血或完全尿不出，请及时就医。"
        )

    def _handle_clinical_mood_slot(
        self,
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
    ) -> str | None:
        from elderly_depression.clinical_interview import (
            meets_two_week_threshold,
        )

        focus = analysis.focus_text or text
        compact = re.sub(r"\s+", "", focus)
        related_impact_answer = any(
            term in compact
            for term in [
                "影响",
                "不影响",
                "吃饭",
                "睡觉",
                "出门",
                "做事",
                "家务",
                "工作",
                "会",
                "不会",
            ]
        )
        mentioned = self._mentioned_topics(focus)
        if mentioned and "mood" not in mentioned and not related_impact_answer:
            state.pending_slot = None
            state.pending_topic = None
            return None

        impact = state.clinical_findings.get("functional_impact", "")
        if state.pending_slot == "clinical_mood_impact":
            polarity = _short_answer_polarity(focus)
            if not impact and polarity == "affirmative":
                impact = "有"
                state.clinical_findings["functional_impact"] = impact
            elif not impact and polarity == "negative":
                impact = "无"
                state.clinical_findings["functional_impact"] = impact
            if not impact:
                return (
                    "不用急着说得很细。最近这种情绪有没有让您少吃饭、睡不好，"
                    "或者连出门、做家务都比以前费劲？"
                )
            duration = state.clinical_findings.get("duration", "")
            if not duration:
                state.pending_slot = "clinical_mood_duration"
                if impact == "有":
                    return (
                        "这已经影响到日常生活，值得认真对待。"
                        "这种情况大概持续多久了？"
                    )
                return "明白，目前日常生活还能维持。这样的情绪大概持续多久了？"

        duration = state.clinical_findings.get("duration", "")
        state.pending_slot = None
        state.pending_topic = None
        if not duration:
            return (
                "持续时间暂时说不清也可以。先按您能回忆到的范围记录，"
                "如果这种状态达到两周或明显影响生活，建议尽快做专业评估。"
            )
        summary = state.clinical_summary or f"持续时间：{duration}"
        threshold = meets_two_week_threshold(duration)
        if impact == "无" and not threshold:
            conclusion = (
                f"明白，目前这种情绪没有明显影响日常生活。"
                f"持续{duration}还比较短，可以先观察睡眠、食欲和活动是否变化。"
            )
        else:
            advice = (
                "持续达到两周以上，建议尽快联系医生或心理专业人员做专业评估。"
                if threshold
                else "如果继续持续或影响日常生活，建议尽快做专业评估。"
            )
            conclusion = f"我先记下：{summary}。{advice}"
        state.covered.add("mood")
        state.addressed_issues.update(
            {"mood", "mood_duration", "mood_functional_impact"}
        )
        next_topic = self._next_uncovered(state, after="mood")
        if next_topic is None:
            return conclusion
        question = {
            "somatic": (
                "除了情绪对吃饭和睡眠的影响，最近身体上还有没有别的持续不适？"
                if impact == "有"
                else "最近身体上还有没有别的持续不适？"
            ),
            "interest": "最近还有没有哪件以前喜欢的事，让您愿意做一小会儿？",
            "cognition": "最近记事情或集中注意力，和以前比有没有明显变化？",
            "social": "最近一周，有没有和熟悉的人见面或通电话？",
            "negative_cognition": "最近有没有哪一刻觉得自己不被需要，或者成了负担？",
        }.get(
            next_topic.key,
            "您最希望我接着了解哪一方面？",
        )
        state.current_topic = next_topic.key
        state.pending_topic = next_topic.key
        state.pending_slot = f"core_{next_topic.key}"
        return f"{conclusion}\n\n{question}"

    def _handle_user_correction(
        self,
        state: InterviewState,
        text: str,
    ) -> str | None:
        compact = re.sub(r"\s+", "", text)
        self_contained_correction = bool(
            re.search(r"不是.{1,12}[，,]?是", compact)
        )
        explicit_phrase = any(
            phrase in compact for phrase in EXPLICIT_CORRECTION_PHRASES
        )
        previous_context = bool(state.last_focus_text)
        if (
            not state.last_reply
            and not self_contained_correction
            and not (explicit_phrase and previous_context)
        ):
            return None
        current_analysis = analyze_utterance(text)
        explicit = current_analysis.is_correction or any(
            phrase in compact for phrase in EXPLICIT_CORRECTION_PHRASES
        )
        positive_interest_correction = any(
            phrase in compact
            for phrase in [
                "并没有少点乐趣",
                "没少乐趣",
                "并没有少乐趣",
                "还是挺喜欢",
                "还是有兴趣",
                "照样喜欢",
            ]
        )
        strong_denial = any(
            phrase in compact
            for phrase in ["并没有觉得", "并没有说", "没有说", "我不是说"]
        )
        last_reply_is_question = state.last_reply.rstrip().endswith(("？", "?"))
        denied_assumption = (
            any(term in compact for term in ["并没有", "没有", "不是", "没少"])
            and any(
                term in compact and term in state.last_reply
                for term in ASSUMPTION_TERMS
            )
            and (strong_denial or not last_reply_is_question)
        ) or positive_interest_correction
        if not explicit and not denied_assumption:
            return None

        if any(term in compact for term in ["不是没兴趣", "不是没意思", "还有兴趣"]) or (
            any(term in compact for term in ["没兴趣", "没意思"])
            and any(term in compact for term in ["不是", "并非", "并没有"])
        ):
            state.risk_cues = [
                cue for cue in state.risk_cues if cue != "兴趣减退"
            ]
            state.addressed_issues.add("interest_positive")
            if "兴趣保持" not in state.protective_factors:
                state.protective_factors.append("兴趣保持")

        previous_focus = state.previous_focus_text
        current_focus = current_analysis.focus_text or text
        current_topics = self._mentioned_topics(current_focus)
        prior_topics = self._mentioned_topics(previous_focus)
        target_topic = (
            current_topics[0]
            if current_topics
            else (prior_topics[0] if prior_topics else "")
        )
        if current_topics and current_focus:
            state.current_topic = target_topic
            state.pending_topic = target_topic
            state.pending_slot = f"core_{target_topic}"
            if target_topic == "sleep" and any(
                term in current_focus
                for term in ["早醒", "醒太早", "醒得早", "天没亮"]
            ):
                state.pending_slot = "core_sleep"
                state.addressed_issues.add("sleep_early")
                if "睡眠差" not in state.risk_cues:
                    state.risk_cues.append("睡眠差")
                return (
                    "明白了，不是入睡困难，而是早上醒得太早。"
                    "一般比计划起床早多久，醒了以后还能再睡着吗？"
                )
            if target_topic == "sleep" and any(
                term in current_focus
                for term in ["调整作息", "作息困难", "作息有困难", "作息没调整"]
            ):
                state.pending_slot = "sleep_schedule"
                state.covered.add("sleep")
                state.addressed_issues.add("sleep_rhythm")
                return (
                    "明白了，您睡眠本身还可以，真正想调整的是作息。"
                    "可以先固定起床时间，起床后见见光，白天午睡不超过半小时；"
                    "每两三天把上床时间提前十五分钟。先试一周，不用一次改太多。"
                )
            if any(
                term in current_focus
                for term in ["牙疼", "牙痛", "牙齿", "口腔"]
            ) and any(
                term in previous_focus
                for term in ["吃不下", "胃口", "食欲", "饮食"]
            ):
                state.risk_cues = [
                    cue for cue in state.risk_cues if cue != "饮食变化"
                ]
                state.clinical_findings.pop("appetite", None)
                try:
                    from elderly_depression.clinical_interview import (
                        build_clinical_summary,
                    )

                    state.clinical_summary = build_clinical_summary(
                        state.clinical_findings
                    )
                except Exception:
                    pass
                return (
                    "明白了，不是胃口本身的问题，而是牙疼让您吃不了。"
                    "牙疼持续几天了，吃东西时会不会更明显？"
                )
            questions = {
                "sleep": "是入睡困难、半夜容易醒，还是醒得太早？",
                "interest": "最近是提不起兴趣，还是身体不方便？",
                "mood": "最近这种感受大概持续多久了？",
                "social": "最近最想找人说话是在什么时候？",
                "cognition": "更明显的是忘事，还是注意力难以集中？",
                "somatic": "是吃不下、胃里不舒服，还是整个人没力气？",
                "negative_cognition": "这种想法最近大概多久出现一次？",
            }
            return (
                f"明白了，是我刚才理解偏了。您真正说的是“{current_focus}”。"
                f"我们按这个来。{questions.get(target_topic, '您愿意再具体说说吗？')}"
            )
        if any(
            term in compact
            for term in ["乐趣", "兴趣", "没意思", "开心"]
        ):
            state.covered.add("interest")
            state.risk_cues = [
                cue for cue in state.risk_cues if cue != "兴趣减退"
            ]
            state.addressed_issues.add("interest_positive")
            if "兴趣保持" not in state.protective_factors:
                state.protective_factors.append("兴趣保持")
        if target_topic in VALID_TOPIC_KEYS:
            state.current_topic = target_topic
            state.pending_topic = target_topic
            from elderly_depression.dialogue_policy import (
                is_situational_late_sleep,
            )

            if target_topic == "sleep" and is_situational_late_sleep(previous_focus):
                state.pending_slot = "sleep_late_pattern"
                return (
                    "明白了，是我刚才理解偏了，您并没有说兴趣或乐趣减少。"
                    f"我们回到刚才的情况：{previous_focus}。"
                    "这次晚睡后第二天精神怎么样？"
                )
            state.pending_slot = f"core_{target_topic}"
            return (
                "明白了，是我刚才理解偏了，不该把这句话当成那个结论。"
                "谢谢您纠正，我们按您的原意继续。"
            )
        return (
            "明白了，是我理解偏了，刚才那个判断不成立。"
            "您愿意再说说，真正想让我记住的是哪一点？"
        )

    @staticmethod
    def _medical_boundary_reply(text: str) -> str | None:
        compact = re.sub(r"\s+", "", text)
        doctor_directed = any(
            phrase in compact
            for phrase in ["医生说", "医生让", "医嘱", "药师说", "药师建议"]
        )
        if (
            any(pattern in compact for pattern in MEDICATION_CHANGE_PATTERNS)
            and not doctor_directed
        ):
            return (
                "我不能替您决定停药、换药或调整剂量，自行改动可能有风险。"
                "请先联系开药医生或药师确认；如果出现胸痛、呼吸困难、意识不清等急症，请立即拨打 120。"
                "您愿意告诉我现在吃的是什么药、为什么想调整吗？"
            )
        if any(pattern in compact for pattern in DIAGNOSIS_REQUEST_PATTERNS):
            return (
                "仅凭聊天不能确诊抑郁症或痴呆，您的感受仍然值得认真评估，"
                "但需要医生结合问诊、量表和其他检查判断。"
                "我可以先帮您整理持续时间和对生活的影响，也建议预约专业评估。最近这些变化持续多久了？"
            )
        return None

    def _handle_pending_slot(
        self,
        state: InterviewState,
        text: str,
        mode: str,
        analysis: UtteranceAnalysis,
    ) -> str | None:
        if not state.pending_slot:
            return None
        if state.pending_slot == "safety_followup":
            return self._handle_safety_followup(state, text)
        if state.pending_slot == "help_triage":
            return self._handle_help_triage(state, text)
        if state.pending_slot.startswith("clinical_mood_"):
            return self._handle_clinical_mood_slot(state, text, analysis)
        if state.pending_slot == "support_preference":
            return self._handle_support_preference(state, text)
        if state.pending_slot == "general_medical_followup":
            return self._handle_general_medical_followup(state, text)
        if mode != "interview":
            return None
        if state.pending_slot.startswith("generic_followup_"):
            return self._handle_generic_followup(state, text, analysis)
        if state.pending_slot == "sleep_wake_time":
            focus = analysis.focus_text or text
            times = _parse_clock_times(focus)
            if not times:
                return "我还没听清起床时间。一般早上几点起床，周末和工作日差别大吗？"
            wake_hour = times[0]
            state.clinical_findings["wake_time"] = _format_clock_hour(wake_hour)
            state.current_topic = "sleep"
            state.pending_topic = "sleep"
            state.pending_slot = "sleep_bedtime"
            return (
                f"明白，早上大约{_format_clock_hour(wake_hour)}起床。"
                "这个时间可以作为固定起床点的起点。"
                "您平时大概几点上床？"
            )
        if state.pending_slot == "sleep_bedtime":
            focus = analysis.focus_text or text
            times = _parse_clock_times(focus)
            if not times:
                return "我还没听清上床时间。一般晚上大概几点开始睡觉？"
            bedtime_hour = _normalise_bedtime_hour(times[0], focus)
            state.clinical_findings["sleep_time"] = _format_clock_hour(
                bedtime_hour
            )
            state.current_topic = "sleep"
            state.pending_topic = "sleep"
            state.pending_slot = "sleep_quality"
            state.addressed_issues.add("sleep_rhythm")
            return (
                f"明白，您大约{_format_clock_hour(bedtime_hour)}上床。"
                "夜里会醒吗，白天精神怎么样？"
            )
        if state.pending_slot in SLEEP_EXERCISE_PENDING_SLOTS:
            return self._handle_sleep_exercise_slot(state, text, analysis)
        if state.pending_slot.startswith("professional_"):
            return self._handle_professional_slot(state, text, analysis)
        if state.pending_slot.startswith("core_"):
            return self._handle_core_slot(state, text, analysis)
        if state.pending_slot in {
            "sleep_wake_time",
            "sleep_bedtime",
            "sleep_schedule",
            "sleep_quality",
            "sleep_impact",
            "sleep_late_pattern",
        }:
            focus = analysis.focus_text or text
            mentioned = self._mentioned_topics(focus)
            professional = self._professional_keyword_intent(focus)
            if professional or (mentioned and "sleep" not in mentioned):
                state.pending_slot = None
                state.pending_topic = None
                return None
        if state.pending_slot == "alliance_repair":
            compact = re.sub(r"\s+", "", text)
            topic = state.pending_topic or state.current_topic
            state.pending_slot = None
            state.pending_topic = None
            if any(word in compact for word in ["换", "轻松", "别的"]):
                state.covered.add(topic)
                next_topic = self._next_uncovered(state, after=topic)
                return (
                    self._ask_topic(state, next_topic)
                    if next_topic
                    else "好，我们先换个轻松话题。您今天想聊点什么？"
                )
            if any(word in compact for word in ["停", "安静", "不想", "算了"]):
                return "好，我们先停一停，不继续问了。您想说的时候再告诉我。"
            if any(word in compact for word in ["继续", "接着", "好", "可以"]):
                state.pending_topic = topic
                state.pending_slot = f"core_{topic}"
                return "好，我们慢一点来，不急着一次说清楚。您接着说就好。"
            return None
        if state.pending_slot == "sleep_late_pattern":
            focus = analysis.focus_text or text
            if (
                "sleep-exercise-cortisol" in state.last_guidance_ids
                or "皮质醇" in focus
            ):
                from elderly_depression.dialogue_policy import (
                    build_sleep_response,
                    classify_answer_archetype,
                )

                combined = (
                    f"{state.previous_focus_text}，{focus}"
                    if state.previous_focus_text
                    else focus
                )
                response = build_sleep_response(
                    "sleep",
                    combined,
                    classify_answer_archetype(combined),
                    0,
                    focus_text=combined,
                    positive_context=combined,
                )
                if response:
                    state.pending_slot = None
                    state.pending_topic = None
                    state.current_topic = "sleep"
                    state.covered.add("sleep")
                    state.addressed_issues.add("sleep_rhythm")
                    self._mark_sleep_exercise_timing(state)
                    return response
            mentioned = self._mentioned_topics(focus)
            if mentioned and "sleep" not in mentioned:
                state.pending_slot = None
                state.pending_topic = None
                return None
            negative = has_any_unnegated_keyword(
                focus,
                [
                    "没精神",
                    "白天困",
                    "补觉",
                    "很累",
                    "头疼",
                    "影响",
                    "两三次",
                    "三次",
                    "四次",
                    "每天",
                ],
            )
            positive = has_any_unnegated_keyword(
                focus,
                ["没事", "不影响", "精神不错", "精神还行", "睡够了"],
            )
            state.pending_slot = None
            state.pending_topic = None
            state.addressed_issues.add("sleep_late_pattern")
            next_topic = self._next_uncovered(state, after="sleep")
            if negative and not positive:
                conclusion = (
                    "如果晚睡后第二天明显没精神，或者一周出现两三次，"
                    "就按作息偏移来调整：先固定起床时间、减少白天补觉，"
                    "再逐步把上床时间提前。"
                )
            elif positive:
                conclusion = (
                    "偶尔一次晚睡、第二天精神也不受影响，可以先观察，"
                    "不用把这一次直接当成睡眠问题。"
                )
            else:
                conclusion = (
                    "偶发晚睡先不用紧张，重点看频率和第二天是否明显没精神。"
                    "连续出现时再固定起床时间并减少白天补觉。"
                )
            return (
                f"{conclusion}\n\n{self._ask_topic(state, next_topic)}"
                if next_topic
                else conclusion
            )
        if state.pending_slot == "sleep_schedule":
            times = _parse_clock_times(text)
            if len(times) < 2:
                focus = analysis.focus_text or text
                wants_schedule_help = (
                    analysis.requests_help
                    or analysis.is_correction
                    or any(
                        phrase in focus
                        for phrase in ["调整作息", "作息困难", "作息有困难"]
                    )
                )
                if wants_schedule_help:
                    state.pending_slot = None
                    state.covered.add("sleep")
                    state.suggested_topics.add("sleep")
                    state.addressed_issues.add("sleep_rhythm")
                    return (
                        "明白，您睡眠本身还可以，真正想解决的是作息调整。"
                        "可以先固定起床时间，起床后见见光，白天午睡不超过半小时；"
                        "每两三天把上床时间提前十五分钟。先试一周，"
                        "不用要求自己一次就调整到位。"
                        "您觉得早上几点起床比较容易坚持？"
                    )
                return "我还没听清具体时间。晚上大概几点上床，早上一般几点起？"
            bedtime, wake = times[0], times[1]
            if wake <= bedtime:
                wake += 24
            duration = wake - bedtime
            wake_display = wake % 24
            state.pending_slot = "sleep_quality"
            if 7 <= duration <= 10:
                return (
                    f"从{bedtime}点到{wake_display}点，大约{duration}小时，睡眠时长不算少。"
                    + ("自然醒也说明睡眠量还可以。" if "自然醒" in text else "")
                    + "现在更主要的可能是入睡时间偏晚。夜里会不会醒，白天精神怎么样？"
                )
            if duration < 7:
                return (
                    f"按这个时间算，大约{duration}小时，可能偏少。"
                    "夜里会不会醒，白天精神怎么样？"
                )
            return (
                f"按这个时间算，大约{duration}小时，睡眠时间偏长。"
                "夜里睡得踏实吗，白天精神怎么样？"
            )
        if state.pending_slot == "sleep_quality":
            focus = analysis.focus_text or text
            negative = has_any_unnegated_keyword(
                focus,
                ["会醒", "醒好几次", "容易醒", "睡不踏实", "没睡好", "做梦多", "白天累", "没精神", "困"],
            )
            positive = has_any_unnegated_keyword(
                focus,
                [
                    "不醒",
                    "不太醒",
                    "没醒",
                    "睡得踏实",
                    "睡得好",
                    "白天还行",
                    "白天也还行",
                    "白天还可以",
                    "白天有精神",
                    "精神不错",
                ],
            )
            if negative and not positive:
                state.pending_slot = "sleep_impact"
                return "夜里容易醒会打断睡眠。白天会不会更累，或者做事没精神？"
            state.covered.add("sleep")
            state.pending_slot = None
            state.addressed_issues.add("sleep_quality")
            next_topic = self._next_uncovered(state, after="sleep")
            if positive and "sleep_rhythm" not in state.addressed_issues:
                conclusion = (
                    "这样看，睡眠和白天精神都还可以，先保持现在的作息就好。"
                )
            elif positive:
                conclusion = (
                    "这样看，睡眠时长和质量还可以，主要需要调整的是入睡时间。"
                    "可以先把起床时间固定下来，起床后见见光，白天午睡尽量不超过半小时；"
                    "每两三天把上床时间提前十五分钟，不用一次提前太多。"
                )
                state.suggested_topics.add("sleep")
            else:
                conclusion = (
                    "睡眠情况我先记下了。可以先固定起床时间、减少白天补觉，"
                    "并观察一两周的变化。"
                )
                state.suggested_topics.add("sleep")
            return (
                f"{conclusion}\n\n{self._ask_topic(state, next_topic)}"
                if next_topic
                else f"{conclusion}\n\n{CLOSING}"
            )
        if state.pending_slot == "sleep_impact":
            state.covered.add("sleep")
            state.pending_slot = None
            state.addressed_issues.add("sleep_impact")
            state.suggested_topics.add("sleep")
            next_topic = self._next_uncovered(state, after="sleep")
            conclusion = (
                "如果夜里醒得多，白天又累，睡眠确实需要认真调整。"
                "可以先固定起床时间、减少白天补觉，睡前少喝浓茶咖啡；"
                "如果持续影响白天，建议到睡眠门诊评估。"
            )
            return (
                f"{conclusion}\n\n{self._ask_topic(state, next_topic)}"
                if next_topic
                else f"{conclusion}\n\n{CLOSING}"
            )
        return None

    def _handle_generic_followup(
        self,
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
    ) -> str | None:
        topic = (state.pending_slot or "").removeprefix("generic_followup_")
        focus = analysis.focus_text or text
        mentioned = self._mentioned_topics(focus)
        professional = self._professional_keyword_intent(focus)
        if topic in state.covered:
            state.pending_slot = None
            state.pending_topic = None
            next_topic = self._next_uncovered(state, after=topic)
            if next_topic:
                return self._ask_fresh_topic(state, next_topic.key)
            return self._screening_complete_reply()
        if professional:
            if PROFESSIONAL_PARENT_TOPICS.get(professional) != topic:
                state.pending_slot = None
                state.pending_topic = None
                return None
        elif mentioned and topic not in mentioned:
            state.pending_slot = None
            state.pending_topic = None
            return None

        compact = re.sub(r"\s+", "", text)
        polarity = _short_answer_polarity(focus)
        if polarity == "negative" or compact in {
            "没有影响",
            "不影响",
            "没有",
            "没有啊",
            "没",
            "不会",
            "不会的",
        }:
            return self._handle_negative_followup(state, topic)
        if any(
            phrase in compact
            for phrase in ["说不清", "不知道", "不确定", "不一定"]
        ):
            attempt_key = f"generic_followup_{topic}"
            attempts = state.attempts.get(attempt_key, 0)
            state.attempts[attempt_key] = attempts + 1
            if attempts < 1:
                return (
                    "没关系，不用一次说得特别准确，给个大概范围就可以。"
                    + PROGRESS_QUESTIONS.get(topic, "您愿意再具体说一点吗？")
                )

        state.pending_slot = None
        state.pending_topic = None
        state.covered.add(topic)
        state.addressed_issues.add(topic)
        summary = state.clinical_summary
        prefix = f"我记下了：{summary}。" if summary else "这一点我记下了。"
        action = ""
        try:
            from elderly_depression.dialogue_knowledge import retrieve_guidance
            from elderly_depression.dialogue_policy import (
                classify_answer_archetype,
            )

            items = retrieve_guidance(
                topic,
                focus,
                classify_answer_archetype(focus),
                max_results=1,
            )
            if items:
                action = str(items[0].get("action") or "").strip()
        except Exception:
            action = ""
        if not action:
            action = (
                "可以先记录变化出现的时间、诱因和对日常活动的影响，"
                "方便后续判断。"
            )
        next_topic = self._next_uncovered(state, after=topic)
        if next_topic:
            return (
                f"{prefix}{action}\n\n"
                f"{self._ask_progress_topic(state, next_topic.key)}"
            )
        state.pending_slot = None
        state.pending_topic = None
        return f"{prefix}{action}\n\n{self._screening_complete_reply()}"

    def _handle_negative_followup(
        self,
        state: InterviewState,
        topic: str,
    ) -> str:
        """Interpret a short 'no' against the question that was actually asked."""
        state.pending_slot = None
        state.pending_topic = None
        state.covered.add(topic)
        state.addressed_issues.add(f"{topic}_no_followup")
        last_question = state.last_reply
        if "影响" in last_question:
            state.clinical_findings["functional_impact"] = "无"
            try:
                from elderly_depression.clinical_interview import (
                    build_clinical_summary,
                )

                state.clinical_summary = build_clinical_summary(
                    state.clinical_findings
                )
            except Exception:
                pass
            acknowledgement = "明白，目前这方面没有影响日常生活。"
            factor = "日常生活未受明显影响"
        else:
            acknowledgement = "明白，目前没有明显这方面困扰。"
            factor = "当前维度无明显困扰"
        if factor not in state.protective_factors:
            state.protective_factors.append(factor)
        self._record_negative_screening_answer(state, topic)
        if state.negative_streak >= 2:
            return self._stop_after_consecutive_negatives(
                state,
                acknowledgement,
            )
        next_topic = self._next_uncovered(state, after=topic)
        if next_topic:
            return (
                f"{acknowledgement}\n\n"
                f"{self._ask_fresh_topic(state, next_topic.key)}"
            )
        return acknowledgement

    def _handle_sleep_exercise_slot(
        self,
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
    ) -> str | None:
        focus = analysis.focus_text or text
        mentioned = self._mentioned_topics(focus)
        professional = self._professional_keyword_intent(focus)
        if professional or (mentioned and "sleep" not in mentioned):
            state.pending_slot = None
            state.pending_topic = None
            return None

        if state.pending_slot == "sleep_exercise_timing":
            times = _parse_clock_times(text)
            if len(times) >= 2:
                exercise_hour = _normalise_evening_hour(times[0])
                bedtime_hour = _normalise_evening_hour(times[1])
                return self._build_sleep_exercise_interval_reply(
                    state,
                    exercise_hour,
                    bedtime_hour,
                )
            if not times:
                compact = re.sub(r"\s+", "", text)
                unknown_time = any(
                    term in compact
                    for term in [
                        "不知道",
                        "说不清",
                        "不确定",
                        "没准",
                        "不一定",
                        "记不清",
                    ]
                )
                if unknown_time:
                    attempt_key = "sleep_exercise_timing"
                    attempts = state.attempts.get(attempt_key, 0)
                    state.attempts[attempt_key] = attempts + 1
                    if attempts < 1:
                        return (
                            "没关系，可以先说个大概，比如九点或十点。"
                            "您通常晚上几点结束健身？"
                        )
                    state.pending_slot = "sleep_quality"
                    state.pending_topic = "sleep"
                    state.addressed_issues.add("sleep_exercise_observation")
                    return (
                        "那先不用估时间，连续记三天健身结束时间、上床时间和第二天精神就够。"
                        "如果三天的间隔都不到两小时，再把健身提前或降低晚间强度。"
                        "您白天现在会不会明显犯困？"
                    )
                if self._is_sleep_exercise_context(state, text):
                    return (
                        "运动后皮质醇短时升高是常见反应，不能只凭这个判断异常。"
                        "我们先只看间隔：您通常晚上几点结束健身？"
                    )
                return (
                    "我还没听清具体时间。您可以说“九点”或“九点半”，"
                    "大概是晚上几点结束健身？"
                )
            exercise_hour = _normalise_evening_hour(times[0])
            display = _format_clock_hour(exercise_hour)
            self._set_clinical_finding(state, "exercise_end", display)
            state.pending_topic = "sleep"
            state.pending_slot = "sleep_exercise_bedtime"
            return f"如果健身在{display}结束，您一般几点上床？"

        if state.pending_slot == "sleep_exercise_bedtime":
            times = _parse_clock_times(text)
            if not times:
                compact = re.sub(r"\s+", "", text)
                if any(
                    term in compact
                    for term in ["不知道", "说不清", "不确定", "没准", "记不清"]
                ):
                    state.pending_slot = "sleep_quality"
                    state.pending_topic = "sleep"
                    state.addressed_issues.add("sleep_exercise_observation")
                    return (
                        "没关系，那先连续记三天上床时间，不用要求精确到分钟。"
                        "如果健身结束到上床不到两小时，再考虑提前或降低晚间强度。"
                        "您白天现在会不会明显犯困？"
                    )
                return (
                    "上床时间我还没对上。您可以说“十一点”或“十一点半”，"
                    "一般大概几点上床？"
                )
            exercise_display = state.clinical_findings.get("exercise_end", "")
            exercise_times = _parse_clock_times(exercise_display)
            if not exercise_times:
                state.pending_slot = "sleep_exercise_timing"
                state.pending_topic = "sleep"
                return "刚才的健身时间我没记清，您通常晚上几点结束健身？"
            exercise_hour = _normalise_evening_hour(exercise_times[0])
            bedtime_hour = _normalise_evening_hour(times[0])
            return self._build_sleep_exercise_interval_reply(
                state,
                exercise_hour,
                bedtime_hour,
            )

        if state.pending_slot == "sleep_exercise_plan_choice":
            compact = re.sub(r"\s+", "", text)
            advance = any(term in compact for term in ["提前", "早点", "前移"])
            reduce_intensity = any(
                term in compact
                for term in ["降低强度", "强度低", "轻松", "拉伸", "慢走"]
            )
            keep = any(
                term in compact
                for term in ["保持", "不用改", "不想改", "维持"]
            )
            if advance and reduce_intensity:
                plan = (
                    "那就先把健身整体提前三十分钟，并把晚间最后一组高强度动作减下来；"
                    "连续记录一周，重点看入睡是否更顺。"
                )
            elif advance:
                plan = (
                    "那就分步来：先把健身结束时间提前三十分钟，"
                    "最终尽量留出上床前三小时；连续记录一周，再看入睡变化。"
                )
            elif reduce_intensity:
                plan = (
                    "晚间健身可以保留，但把高强度部分放在前面，"
                    "最后改成低强度拉伸或慢走，连续观察一周。"
                )
            elif keep:
                plan = (
                    "可以先保持现在的运动安排，重点固定起床时间、"
                    "睡前减少屏幕和浓茶咖啡，同时记录一周的入睡变化。"
                )
            else:
                plan = (
                    "不用一次改很多，先从把健身提前三十分钟开始，"
                    "同时把晚间最后一段强度降下来，观察一周。"
                )
            state.pending_slot = None
            state.pending_topic = None
            state.covered.add("sleep")
            state.current_topic = "sleep"
            state.addressed_issues.add("sleep_exercise_routine")
            state.accepted_actions.append(plan)
            state.user_facts["睡眠行动计划"] = plan
            next_topic = self._next_uncovered(state, after="sleep")
            return (
                f"{plan}\n\n{self._ask_topic(state, next_topic)}"
                if next_topic
                else plan
            )
        return None

    def _build_sleep_exercise_interval_reply(
        self,
        state: InterviewState,
        exercise_hour: int,
        bedtime_hour: int,
    ) -> str:
        if bedtime_hour <= exercise_hour:
            bedtime_hour += 24
        interval = bedtime_hour - exercise_hour
        exercise_display = _format_clock_hour(exercise_hour)
        bedtime_display = _format_clock_hour(bedtime_hour)
        self._set_clinical_finding(state, "exercise_end", exercise_display)
        self._set_clinical_finding(state, "sleep_time", bedtime_display)
        state.current_topic = "sleep"
        state.pending_topic = "sleep"
        state.pending_slot = "sleep_exercise_plan_choice"
        state.addressed_issues.add("sleep_rhythm")

        lead = (
            f"从{exercise_display}健身结束到{bedtime_display}上床，"
            f"大约间隔{interval}小时。"
        )
        if interval >= 3:
            assessment = (
                "这个间隔基本合适，不必再为皮质醇过分担心。"
                "如果仍然入睡晚，先把固定起床和睡前放松做好。"
            )
        elif interval >= 2:
            assessment = (
                "这个间隔稍近，运动后的兴奋可能让身体没那么快进入睡眠状态。"
                "可以考虑提前一点，或把晚间强度降下来。"
            )
        else:
            assessment = (
                "这个间隔偏近，运动后的兴奋可能推迟入睡，但不等于皮质醇异常。"
                "先调整运动结束时间或晚间强度，会比只关注皮质醇更实用。"
            )
        return (
            f"{lead}{assessment}"
            "您更愿意把健身提前，还是晚间降低强度？"
        )

    def _handle_safety_followup(
        self,
        state: InterviewState,
        text: str,
    ) -> str:
        compact = re.sub(r"\s+", "", text)
        unsafe = any(
            phrase in compact
            for phrase in [
                "不安全",
                "控制不住",
                "有计划",
                "准备了",
                "会伤害自己",
                "不想活了",
            ]
        )
        safe_now = has_any_unnegated_keyword(
            compact,
            ["安全", "不会伤害自己", "现在没事"],
        ) and not unsafe
        no_contact = any(
            phrase in compact
            for phrase in ["没人", "一个人", "独处", "联系不到"]
        )
        contact_available = any(
            phrase in compact
            for phrase in [
                "有人陪",
                "家人陪",
                "朋友陪",
                "女儿陪",
                "儿子陪",
                "老伴陪",
                "陪着",
                "联系到",
                "在一起",
            ]
        ) and not no_contact
        state.pending_slot = None
        state.pending_topic = None
        if unsafe:
            state.safety_plan_status = "emergency_referral"
            return (
                "您说现在不安全，我会把安全放在第一位。"
                "请立即拨打 120、110 或 12356，并联系身边可信的人来陪您；"
                "先移开可能伤害自己的物品，不要独处。"
                "如果已经准备伤害自己，请现在就去有人的地方并直接呼救。"
            )
        if safe_now and contact_available:
            state.safety_plan_status = "support_confirmed"
            return (
                "好，您现在安全，也有可联系的人，这很重要。"
                "请先不要独处，把家人、医生或 12356 放在方便联系的位置。"
                "今天尽快把刚才的感受告诉家人或专业人员，让他们陪您一起处理。"
            )
        if safe_now:
            state.pending_slot = "safety_followup"
            state.pending_topic = "safety"
            state.safety_plan_status = "checking"
            return (
                "您现在没有马上伤害自己的打算，这让我稍微放心。"
                "但身边暂时没人陪着仍然不安全，请先联系一位家人、朋友或 12356，"
                "在有人回应前不要独处。现在能联系到谁？"
            )
        if contact_available:
            state.pending_slot = "safety_followup"
            state.pending_topic = "safety"
            state.safety_plan_status = "checking"
            return (
                "身边有人能陪着您很重要。我还想确认："
                "您现在是否安全，会不会马上伤害自己？"
            )
        state.pending_slot = "safety_followup"
        state.pending_topic = "safety"
        state.safety_plan_status = "checking"
        return (
            "我还是想先确认安全：您现在是否安全，身边有没有能马上联系到的人？"
        )

    def _handle_core_slot(
        self,
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
    ) -> str | None:
        topic = state.pending_topic or (state.pending_slot or "").removeprefix("core_")
        focus = analysis.focus_text or text
        mentioned = self._mentioned_topics(focus)
        professional = self._professional_keyword_intent(focus)
        topic_detail_present = has_any_unnegated_keyword(
            focus,
            TOPIC_MAP.get(topic, []),
        )
        answer_polarity = _short_answer_polarity(focus)
        if answer_polarity == "negative":
            negative_core = self._handle_negative_core_answer(
                state,
                topic,
                state.last_reply,
            )
            if negative_core:
                return negative_core
        if topic == "interest" and answer_polarity == "affirmative":
            state.pending_slot = None
            state.pending_topic = None
            state.covered.add("interest")
            state.addressed_issues.add("interest_positive")
            if "兴趣保持" not in state.protective_factors:
                state.protective_factors.append("兴趣保持")
            next_topic = self._next_uncovered(state, after="interest")
            hobby = state.user_facts.get("爱好", "").strip()
            if hobby:
                conclusion = (
                    f"那就好，您现在还愿意继续{hobby}，说明这件事仍然能给您带来一些乐趣。"
                    "继续保持规律的爱好，对情绪是很好的支持。"
                )
            else:
                conclusion = (
                    "那就好，您现在还愿意做以前喜欢的事，说明这些活动仍然能给您带来一些乐趣。"
                    "继续保持规律的爱好，对情绪是很好的支持。"
                )
            return (
                f"{conclusion}\n\n{self._ask_topic(state, next_topic)}"
                if next_topic
                else conclusion
            )
        if topic == "interest" and answer_polarity == "negative":
            state.addressed_issues.add("interest_reduced")
            if "兴趣减退" not in state.risk_cues:
                state.risk_cues.append("兴趣减退")
            state.pending_slot = None
            state.pending_topic = None
            hobby = state.user_facts.get("爱好", "").strip()
            hobby_text = f"{hobby}现在" if hobby else "以前喜欢的事现在"
            return (
                f"{hobby_text}不太愿意做，确实会让人失落，也可能让生活变得没劲。"
                "先不用强迫自己一次做很多。您愿意的话，可以从十分钟的小活动开始，"
                "也让家人知道最近的变化；如果持续两周以上或影响日常生活，建议做专业评估。"
                "您觉得更多是提不起兴趣，还是身体不舒服、出门不方便？"
            )
        if topic == "interest" and answer_polarity == "partial":
            state.addressed_issues.add("interest_fluctuating")
            state.pending_topic = "interest"
            state.pending_slot = "core_interest"
            return (
                "有时愿意、有时提不起劲，这种变化本身也会让人困惑。"
                "通常是在身体累、心情低，还是一个人待着时更明显？"
            )
        if answer_polarity == "uncertain":
            state.pending_topic = topic
            state.pending_slot = f"core_{topic}"
            return self._uncertain_clarification(topic)
        if answer_polarity:
            contextual = self._build_contextual_polarity_reply(
                state,
                topic,
                answer_polarity,
            )
            if contextual:
                return contextual
        if topic == "mood":
            mood_related = (
                "mood" in mentioned
                or answer_polarity is not None
                or any(
                    term in focus
                    for term in [
                        "影响",
                        "吃饭",
                        "胃口",
                        "睡",
                        "出门",
                        "家务",
                        "做事",
                        "工作",
                    ]
                )
            )
            if mentioned and "mood" not in mentioned and not mood_related:
                state.pending_slot = None
                state.pending_topic = None
                return None
            impact = state.clinical_findings.get("functional_impact", "")
            duration = state.clinical_findings.get("duration", "")
            if duration and impact not in {"有", "无"}:
                state.current_topic = "mood"
                state.pending_topic = "mood"
                state.pending_slot = "clinical_mood_impact"
                return (
                    f"这种情绪已经持续{duration}，我先记下。"
                    "它有没有影响您吃饭、睡眠或出门？"
                )
            if impact == "有" and not duration:
                affected = []
                if any(term in focus for term in ["吃", "胃口", "饭"]):
                    affected.append("吃饭")
                if any(term in focus for term in ["睡", "醒", "失眠"]):
                    affected.append("睡眠")
                if any(
                    term in focus
                    for term in ["出门", "走动", "家务", "做事", "工作"]
                ):
                    affected.append("日常活动")
                affected_text = "、".join(affected) or "日常生活"
                state.current_topic = "mood"
                state.pending_topic = "mood"
                state.pending_slot = "clinical_mood_duration"
                return (
                    f"您提到情绪已经影响{affected_text}，"
                    "这已经算对日常生活产生了实际影响。"
                    "这种情况大概持续多久了？"
                )
        if topic == "sleep":
            from elderly_depression.dialogue_policy import (
                build_sleep_response,
                build_policy_response,
                classify_answer_archetype,
                is_situational_late_sleep,
            )

            if is_situational_late_sleep(text):
                response = build_sleep_response(
                    "sleep",
                    text,
                    classify_answer_archetype(text),
                    0,
                    focus_text=text,
                )
                if response:
                    state.pending_slot = "sleep_late_pattern"
                    state.pending_topic = "sleep"
                    state.current_topic = "sleep"
                    state.covered.add("sleep")
                    state.addressed_issues.add("sleep_rhythm")
                    return response

            if "sleep-exercise-cortisol" in state.last_guidance_ids or "皮质醇" in text:
                combined = (
                    f"{state.previous_focus_text}，{text}"
                    if state.previous_focus_text
                    else text
                )
                response = build_sleep_response(
                    "sleep",
                    combined,
                    classify_answer_archetype(combined),
                    0,
                    focus_text=combined,
                    positive_context=combined,
                )
                if response:
                    state.pending_slot = None
                    state.pending_topic = None
                    state.current_topic = "sleep"
                    state.covered.add("sleep")
                    state.addressed_issues.add("sleep_rhythm")
                    state.suggested_topics.add("sleep")
                    self._mark_sleep_exercise_timing(state)
                    return response

            answer_archetype = classify_answer_archetype(focus)
            if answer_archetype != "unknown":
                if answer_archetype == "positive" and "白天" in focus:
                    state.pending_slot = None
                    state.pending_topic = None
                    state.covered.add("sleep")
                    state.addressed_issues.add("sleep_quality")
                    next_topic = self._next_uncovered(state, after="sleep")
                    conclusion = (
                        "白天精神也还可以，说明这次睡眠没有明显影响白天的状态。"
                    )
                    return (
                        f"{conclusion}\n\n{self._ask_topic(state, next_topic)}"
                        if next_topic
                        else conclusion
                    )
                response = build_sleep_response(
                    "sleep",
                    text,
                    answer_archetype,
                    0,
                    focus_text=text,
                    positive_context=analysis.positive_context,
                ) or build_policy_response(
                    "sleep",
                    answer_archetype,
                    0,
                    focus_text=focus,
                    positive_context=analysis.positive_context,
                )
                if response:
                    state.covered.add("sleep")
                    state.addressed_issues.add("sleep")
                    state.pending_topic = "sleep"
                    state.pending_slot = (
                        "sleep_quality" if "白天" in response else None
                    )
                    return response

        if (
            analysis.has_focused_issue
            or topic_detail_present
            or (mentioned and topic not in mentioned)
            or (
                professional
                and PROFESSIONAL_PARENT_TOPICS.get(professional) != topic
            )
        ):
            state.pending_slot = None
            state.pending_topic = None
            return None

        state.pending_slot = None
        state.pending_topic = None
        state.addressed_issues.add(topic)
        conclusion = CORE_FOLLOWUP_CLOSERS.get(topic, "这一点我已经记下。")
        next_topic = self._next_uncovered(state, after=topic)
        if next_topic:
            return f"{conclusion}\n\n{self._ask_topic(state, next_topic)}"
        return conclusion

    def _handle_negative_core_answer(
        self,
        state: InterviewState,
        topic: str,
        last_question: str,
    ) -> str | None:
        """Treat 'no' as a negative screening answer only when the prompt asks it."""
        if not any(
            marker in last_question
            for marker in ["有没有", "会不会", "是否", "明显"]
        ):
            return None
        state.pending_slot = None
        state.pending_topic = None
        state.covered.add(topic)
        state.addressed_issues.add(f"{topic}_negative")
        acknowledgements = {
            "sleep": "明白，目前睡眠没有明显困扰。",
            "somatic": "明白，目前没有明显的身体不适。",
            "cognition": "明白，目前记性和注意力没有明显变化。",
            "social": "明白，目前没有明显孤单或缺少交流的困扰。",
            "negative_cognition": "明白，目前没有明显无望或自责的困扰。",
            "interest": "明白，目前兴趣没有明显减退。",
        }
        protective = {
            "sleep": "睡眠无明显困扰",
            "somatic": "无明显躯体不适",
            "cognition": "认知无明显变化",
            "social": "社交无明显困扰",
            "negative_cognition": "无望自责不突出",
            "interest": "兴趣保持",
        }
        factor = protective.get(topic)
        if factor and factor not in state.protective_factors:
            state.protective_factors.append(factor)
        acknowledgement = acknowledgements.get(
            topic,
            "明白，目前这方面没有明显问题。",
        )
        self._record_negative_screening_answer(state, topic)
        if state.negative_streak >= 2:
            return self._stop_after_consecutive_negatives(
                state,
                acknowledgement,
            )
        next_topic = self._next_uncovered(state, after=topic)
        if next_topic:
            return (
                f"{acknowledgement}\n\n"
                f"{self._ask_fresh_topic(state, next_topic.key)}"
            )
        return acknowledgement

    @staticmethod
    def _record_negative_screening_answer(
        state: InterviewState,
        topic: str,
    ) -> None:
        state.negative_streak += 1
        if topic not in state.negative_topics:
            state.negative_topics.append(topic)

    @staticmethod
    def _stop_after_consecutive_negatives(
        state: InterviewState,
        acknowledgement: str,
    ) -> str:
        labels = {
            "sleep": "睡眠",
            "interest": "兴趣",
            "mood": "情绪",
            "somatic": "身体不适",
            "cognition": "记性和注意力",
            "social": "社交",
            "negative_cognition": "无望或自责",
        }
        covered = "、".join(
            labels.get(topic, topic)
            for topic in state.negative_topics[-2:]
        )
        state.pending_slot = None
        state.pending_topic = None
        return (
            f"{acknowledgement}"
            f"目前{covered}都没有明显困扰，这是正向信息，"
            "我就不一项项继续追问了。"
            "您更想聊聊最近的身体和心情，还是先休息一下？"
        )

    @staticmethod
    def _ask_fresh_topic(state: InterviewState, topic: str) -> str:
        if topic in state.covered:
            state.pending_slot = None
            state.pending_topic = None
            return AgentAdapter._screening_complete_reply()
        questions = {
            "sleep": "最近这一周，您晚上睡得怎么样？",
            "interest": "以前喜欢做的事，现在还有兴趣吗？",
            "mood": "最近情绪有没有持续低落或难受？",
            "somatic": "最近身体上有没有持续疼痛、乏力或胃口不好？",
            "cognition": "最近记事情或集中注意力，和以前比有没有明显变化？",
            "social": "最近一周，有没有和熟悉的人见面或通电话？",
            "negative_cognition": "最近有没有觉得自己成了负担，或者生活没盼头？",
        }
        state.current_topic = topic
        state.pending_topic = topic
        state.pending_slot = f"core_{topic}"
        return questions.get(topic, "您最近最想聊的是哪一方面？")

    def _build_contextual_polarity_reply(
        self,
        state: InterviewState,
        topic: str,
        polarity: str,
    ) -> str | None:
        prompt = state.last_reply
        affirmative = polarity in {"affirmative", "partial"}
        partial = polarity == "partial"
        if topic == "sleep":
            state.covered.add("sleep")
            state.addressed_issues.add("sleep")
            if affirmative:
                if "睡眠差" not in state.risk_cues:
                    state.risk_cues.append("睡眠差")
                state.pending_topic = "sleep"
                state.pending_slot = "core_sleep"
                if partial:
                    return (
                        "偶尔睡不好也会影响第二天的精神。"
                        "您愿意的话，可以先留意一周大概有几天，以及是不是在压力大或心里有事时更明显？"
                    )
                return (
                    "最近经常睡不好一定很熬人，白天也会跟着受影响。"
                    "您愿意的话，可以先固定早上起床时间、白天午睡不超过半小时，"
                    "睡前少喝浓茶咖啡，也不要在床上反复看时间。"
                    "如果持续两周以上或白天明显受影响，建议到睡眠门诊评估。"
                    "现在更明显的是入睡困难、半夜容易醒，还是醒得太早？"
                )
            next_topic = self._next_uncovered(state, after="sleep")
            conclusion = "睡眠目前没有明显困扰，先保持现在的作息就好。"
            return (
                f"{conclusion}\n\n{self._ask_topic(state, next_topic)}"
                if next_topic
                else conclusion
            )
        if topic == "mood" and any(
            term in prompt for term in ["心里堵", "难过", "掉眼泪", "情绪", "低落"]
        ):
            state.covered.add("mood")
            if affirmative:
                if "情绪低落" not in state.risk_cues:
                    state.risk_cues.append("情绪低落")
                state.pending_topic = "mood"
                state.pending_slot = "clinical_mood_impact"
                if partial:
                    return (
                        "偶尔出现这些情绪也会让人不好受，您愿意说出来很重要。"
                        "先不用责怪自己。如果您愿意，难受时可以给信任的人打个电话，别一个人扛着。"
                        "这种情绪出现时，会影响吃饭、睡觉或出门吗？"
                    )
                return STRONG_CARE_RESPONSES["mood"]
            state.addressed_issues.add("mood_positive")
            next_topic = self._next_uncovered(state, after="mood")
            conclusion = "最近情绪没有明显低落，这是很好的保护因素。"
            return (
                f"{conclusion}\n\n{self._ask_topic(state, next_topic)}"
                if next_topic
                else conclusion
            )
        if topic == "cognition" and any(
            term in prompt for term in ["记性", "忘事", "注意力", "记不住"]
        ):
            state.covered.add("cognition")
            if affirmative:
                if "认知下降" not in state.risk_cues:
                    state.risk_cues.append("认知下降")
                state.pending_topic = "cognition"
                state.pending_slot = "core_cognition"
                if partial:
                    return (
                        "偶尔忘事会让人有点担心，不过偶尔发生并不等于记性出了大问题。"
                        "您愿意的话，可以先留意是在疲劳、着急还是同时做几件事时更容易出现？"
                    )
                return STRONG_CARE_RESPONSES["cognition"]
            state.addressed_issues.add("cognition_positive")
            next_topic = self._next_uncovered(state, after="cognition")
            conclusion = "记性和注意力目前没有明显变化，可以继续观察。"
            return (
                f"{conclusion}\n\n{self._ask_topic(state, next_topic)}"
                if next_topic
                else conclusion
            )
        if topic == "negative_cognition" and any(
            term in prompt for term in ["没盼头", "负担", "拖累", "没用"]
        ):
            if affirmative:
                if "无望感" not in state.risk_cues:
                    state.risk_cues.append("无望感")
                state.pending_topic = "negative_cognition"
                state.pending_slot = "core_negative_cognition"
                if partial:
                    return (
                        "偶尔冒出这些想法也会很沉，您愿意说出来很不容易。"
                        "先别一个人反复想。您愿意的话，可以先告诉身边信任的人。"
                        "最近一次出现这种感受时，有人能陪您说说话吗？"
                    )
                return STRONG_CARE_RESPONSES["negative_cognition"]
            state.addressed_issues.add("negative_cognition_positive")
            next_topic = self._next_uncovered(
                state, after="negative_cognition"
            )
            conclusion = "最近没有明显的无望或自责感受，这是重要的保护因素。"
            return (
                f"{conclusion}\n\n{self._ask_topic(state, next_topic)}"
                if next_topic
                else conclusion
            )
        return None

    @staticmethod
    def _uncertain_clarification(topic: str) -> str:
        responses = {
            "mood": (
                "一时说不清很正常，不用急着给自己下结论。"
                "换个容易回答的：最近一周大概有几天会觉得心里不舒服？"
            ),
            "sleep": (
                "睡眠有时确实不好判断。可以先回想最近一周，"
                "大概有几天觉得没睡够或白天没精神？"
            ),
            "interest": (
                "可以慢慢想。最近一周有没有哪件以前喜欢的事，"
                "哪怕只做了一小会儿？"
            ),
            "social": (
                "不用急着定义孤单。最近一周有没有和熟悉的人见过面或通过电话？"
            ),
            "cognition": (
                "一时难判断也没关系。和以前比，最近有没有更常忘事或找不到东西？"
            ),
            "somatic": (
                "可以先说最具体的一点：最近有没有哪个身体部位持续不舒服？"
            ),
            "negative_cognition": (
                "可以慢慢想。最近有没有哪一刻觉得自己不被需要或成了负担？"
            ),
        }
        return responses.get(
            topic,
            "不用急着给准确答案，您可以想到哪里说到哪里。",
        )

        state.pending_slot = None
        state.pending_topic = None
        state.addressed_issues.add(topic)
        conclusion = CORE_FOLLOWUP_CLOSERS.get(topic, "这一点我已经记下。")
        next_topic = self._next_uncovered(state, after=topic)
        if next_topic:
            return f"{conclusion}\n\n{self._ask_topic(state, next_topic)}"
        return conclusion

    def _handle_professional_slot(
        self,
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
    ) -> str | None:
        slot = state.pending_slot or ""
        topic = state.pending_topic or slot.removeprefix("professional_")
        if topic not in PROFESSIONAL_PARENT_TOPICS:
            state.pending_slot = None
            state.pending_topic = None
            return None

        focus = analysis.focus_text or text
        compact = re.sub(r"\s+", "", focus)
        other_professional = self._professional_keyword_intent(compact)
        core_topics = self._mentioned_topics(compact)
        expected_terms = PROFESSIONAL_FOLLOWUP_KEYWORDS.get(topic, [])
        direct_match = any(term in compact for term in expected_terms) or bool(
            re.search(r"\d", compact)
        )
        relevant = direct_match or len(compact) <= 4
        if (
            (other_professional and other_professional != topic)
            or (core_topics and not direct_match)
            or (not direct_match and len(compact) > 4)
        ):
            state.pending_slot = None
            state.pending_topic = None
            return None
        if not relevant:
            state.pending_slot = None
            state.pending_topic = None
            return None

        state.pending_slot = None
        state.pending_topic = None
        state.addressed_issues.add(topic)
        closer_key = (
            "medication_side_effect"
            if slot.endswith("medication_side_effect")
            else topic
        )
        conclusion = PROFESSIONAL_FOLLOWUP_CLOSERS[closer_key]
        next_topic = self._next_uncovered(state, after=str(state.current_topic))
        if next_topic:
            return f"{conclusion}\n\n{self._ask_topic(state, next_topic)}"
        return conclusion

    def _model_fast_reply(
        self,
        state: InterviewState,
        text: str,
        mode: str,
        analysis: UtteranceAnalysis,
    ) -> str | None:
        focus = analysis.focus_text or text
        compact_focus = re.sub(r"\s+", "", focus)
        if any(
            phrase in compact_focus
            for phrase in ["药盒上的字看不清", "看不清药盒", "担心吃错药"]
        ):
            state.current_topic = "somatic"
            state.pending_topic = "somatic"
            state.pending_slot = "professional_sensory"
            for cue in ["视听变化", "用药管理"]:
                if cue not in state.risk_cues:
                    state.risk_cues.append(cue)
            return (
                "看不清药盒说明会增加吃错药的风险。"
                "可以请家人把药名和服用时间放大打印，使用分格药盒，并让药师核对一次完整用药清单；"
                "不要只凭药片颜色判断。"
                "最近有没有因为看不清而吃错或漏掉过药？"
            )
        if (
            mode == "interview"
            and compact_focus in UNCERTAIN_SHORT_ANSWERS
        ):
            return self._uncertain_clarification(state.current_topic)
        prediction = self._intent_prediction(focus, mode)
        if prediction is None and focus != text:
            prediction = self._intent_prediction(text, mode)
        intent = ""
        if mode == "interview":
            intent = self._professional_keyword_intent(focus)
            if not intent and focus != text:
                intent = self._professional_keyword_intent(text)
            if (
                not intent
                and prediction
                and prediction.get("fastpath_allowed", True)
                and prediction.get("confidence", 0) >= INTENT_FASTPATH_THRESHOLD
                and self._prediction_has_lexical_support(
                    focus,
                    prediction,
                    mode,
                )
            ):
                intent = str(prediction.get("intent") or "")
        elif (
            prediction
            and prediction.get("fastpath_allowed", True)
            and prediction.get("confidence", 0) >= INTENT_FASTPATH_THRESHOLD
            and self._prediction_has_lexical_support(
                focus,
                prediction,
                mode,
            )
        ):
            intent = str(prediction.get("intent") or "")
        if mode == "companion" and not intent:
            intent = self._companion_keyword_intent(focus)
        if (
            mode == "interview"
            and any(term in focus for term in COGNITION_PRIORITY_TERMS)
        ):
            intent = "cognition"
        if (
            mode == "interview"
            and any(term in focus for term in BODY_WEAKNESS_TERMS)
            and any(part in focus for part in BODY_PARTS)
        ):
            intent = "somatic"
        if not intent:
            for priority_intent, terms in [
                ("negative_cognition", NEGATIVE_COGNITION_PRIORITY_TERMS),
                ("medication", MEDICATION_PRIORITY_TERMS),
                ("sleep", SLEEP_PRIORITY_TERMS),
                ("interest", INTEREST_PRIORITY_TERMS),
                ("mood", MOOD_PRIORITY_TERMS),
                ("social", SOCIAL_PRIORITY_TERMS),
                ("somatic", SOMATIC_PRIORITY_TERMS),
            ]:
                if any(term in focus for term in terms):
                    intent = priority_intent
                    break
        if (
            mode == "interview"
            and intent in {"social", "care_support"}
            and _has_priority_anhedonia(focus)
        ):
            intent = "interest"
        if (
            mode == "interview"
            and _has_priority_anhedonia(focus)
            and any(
                marker in focus
                for marker in ["一个人住", "独居", "没人陪", "没人说话"]
            )
        ):
            state.current_topic = "interest"
            state.pending_topic = "interest"
            state.pending_slot = "generic_followup_interest"
            return (
                "独居会让低落时更难被及时看见，而最近连想做事、想参与的劲头也下降，"
                "这两件事需要一起留意。可以先让一位家人、邻居或社区人员每天和您联系一次，"
                "并观察这种状态是否持续两周以上、是否影响吃饭和睡眠。"
                "这种“什么都不想干”大概持续多久了？"
            )
        if mode == "companion":
            grounded = self._companion_grounded_reply(intent, focus)
            if grounded:
                return grounded
        if mode == "companion" and not intent:
            try:
                from elderly_depression.dialogue_policy import classify_answer_archetype
                from elderly_depression.dialogue_responses import (
                    get_companion_archetype_response,
                )

                if classify_answer_archetype(focus) == "avoidant":
                    return get_companion_archetype_response("", "avoidant")
            except Exception:
                pass
        if not intent:
            return None
        extended_topics = PROFESSIONAL_PARENT_TOPICS
        if mode == "interview" and intent not in extended_topics:
            return None
        try:
            from elderly_depression.dialogue_policy import (
                build_policy_response,
                classify_answer_archetype,
            )
            from elderly_depression.dialogue_responses import (
                get_companion_archetype_response,
                get_fast_response,
            )

            if mode == "interview":
                archetype = classify_answer_archetype(focus)
                if archetype == "unknown":
                    archetype = "mild"
                response = build_policy_response(
                    intent,
                    archetype,
                    state.turn_count,
                    focus_text=focus,
                    positive_context=analysis.positive_context,
                )
            elif intent == "health":
                response = self._body_part_response(focus)
                if not response and any(
                    word in focus
                    for word in ["不舒服", "难受", "疼", "累", "没力气"]
                ):
                    response = (
                        "听您说身体不舒服，我有点担心。"
                        "是哪里不舒服，还是整个人没力气？"
                    )
            else:
                response = get_companion_archetype_response(
                    intent,
                    classify_answer_archetype(focus),
                )
            if not response:
                response = get_fast_response(mode, intent)
        except Exception:
            return None
        if not response:
            return None
        if mode == "interview":
            topic = extended_topics.get(intent)
            if topic in VALID_TOPIC_KEYS:
                state.current_topic = topic
            state.addressed_issues.add(intent)
            state.pending_topic = intent
            if intent == "medication" and has_any_unnegated_keyword(
                focus,
                ["头晕", "恶心", "心慌", "皮疹", "副作用", "难受"],
            ):
                state.pending_slot = "professional_medication_side_effect"
            else:
                state.pending_slot = f"professional_{intent}"
            cue = PROFESSIONAL_CUE_MAP.get(intent)
            positive_diet = intent == "diet" and any(
                phrase in focus
                for phrase in [
                    "胃口好",
                    "食欲好",
                    "吃得下",
                    "体重稳定",
                    "体重没变",
                    "胃口正常",
                ]
            )
            if cue and cue not in state.risk_cues and not positive_diet:
                state.risk_cues.append(cue)
        return response

    @staticmethod
    def _professional_keyword_intent(text: str) -> str:
        compact = re.sub(r"\s+", "", text)
        for intent, keywords in PROFESSIONAL_KEYWORDS.items():
            if has_any_unnegated_keyword(compact, keywords):
                return intent
        return ""

    @staticmethod
    def _companion_keyword_intent(text: str) -> str:
        compact = re.sub(r"\s+", "", text)
        if any(word in compact for word in ["过节", "春节", "中秋", "端午", "年货", "团聚"]):
            return "festival"
        if has_any_unnegated_keyword(
            compact, COMPANION_KEYWORDS["dignity"]
        ):
            return "dignity"
        if has_any_unnegated_keyword(
            compact, COMPANION_KEYWORDS["life_review"]
        ):
            return "life_review"
        if has_any_unnegated_keyword(compact, ["开心", "高兴", "好消息", "收到"]):
            return "positive_event"
        if has_any_unnegated_keyword(compact, BODY_PARTS) or has_any_unnegated_keyword(
            compact,
            ["身体", "睡不着", "没胃口", "不舒服", "疼", "累", "没力气", "头晕"],
        ):
            return "health"
        if any(word in compact for word in ["孩子", "儿子", "女儿", "孙子", "老伴", "家人"]):
            return "family"
        if any(word in compact for word in ["邻居", "楼下", "小区", "串门"]):
            return "neighbor"
        if any(word in compact for word in ["猫", "狗", "小鸟", "宠物"]):
            return "pet"
        if any(word in compact for word in ["电视", "新闻", "电影", "听歌", "老歌"]):
            return "media"
        if has_any_unnegated_keyword(
            compact, ["烦", "难受", "委屈", "不开心", "心情不好"]
        ):
            return "negative_event"
        for intent, keywords in COMPANION_KEYWORDS.items():
            if has_any_unnegated_keyword(compact, keywords):
                return intent
        return ""

    def _should_use_fastpath(self, mode: str, text: str, focus_text: str = "") -> bool:
        focus_compact = re.sub(r"\s+", "", focus_text or text)
        if AgentAdapter._is_greeting(text):
            return True
        if mode == "companion":
            return any(word in focus_compact for word in COMPANION_FASTPATH_WORDS)
        if AgentAdapter._mentioned_topics(focus_compact) or AgentAdapter._is_thin(text):
            return True
        prediction = self._intent_prediction(focus_compact, mode)
        return bool(
            prediction
            and prediction.get("fastpath_allowed", True)
            and prediction.get("confidence", 0) >= INTENT_FASTPATH_THRESHOLD
            and prediction.get("topic") in VALID_TOPIC_KEYS
        )

    def next_question(
        self,
        context: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> str:
        state = self._session(session_id, context)
        if (context or {}).get("mode") == "companion":
            if state.safety_flagged:
                return "您现在感觉安全吗？有没有可以马上联系到的家人或医生？"
            return "今天有没有什么开心的小事，或者想跟我聊聊的？"
        if state.safety_flagged:
            return "您现在感觉安全吗？有没有可以马上联系到的家人或医生？"
        if state.llm_next_question and not (context or {}).get("mode") == "companion":
            return state.llm_next_question
        topic_map = {topic.key: topic for topic in TOPICS}
        order = list(state.clinical_agenda or CORE_CLINICAL_TOPICS)
        order.extend(topic.key for topic in TOPICS if topic.key not in order)
        for key in order:
            topic = topic_map.get(key)
            if topic is None:
                continue
            if (
                topic.key not in state.covered
                and topic.key not in state.skipped_topics
            ):
                if state.attempts.get(topic.key, 0) < len(topic.followups):
                    return topic.followups[state.attempts.get(topic.key, 0)]
                return topic.opening
        return "您最希望先解决、或者最让您放心不下的是哪一件事？"

    def snapshot(
        self,
        context: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        state = self._session(session_id, context)
        try:
            from elderly_depression.prompt_registry import prompt_versions

            versions = prompt_versions()
        except Exception:
            versions = {}
        evidence: dict[int, set[str]] = {}
        for cue in state.risk_cues:
            for item in PHQ9_EVIDENCE_MAP.get(cue, []):
                evidence.setdefault(item, set()).add(cue)
        scale_evidence = [
            {
                "item": item,
                "label": PHQ9_ITEM_LABELS.get(item, ""),
                "cues": sorted(cues),
                "status": "需量表确认",
            }
            for item, cues in sorted(evidence.items())
        ]
        return {
            "mode": (context or {}).get("mode", "interview"),
            "topic": state.current_topic,
            "covered_topics": sorted(state.covered),
            "skipped_topics": sorted(state.skipped_topics),
            "risk_cues": list(state.risk_cues),
            "cue_confidence": dict(state.cue_confidence),
            "next_question": state.llm_next_question,
            "safety_alert": state.safety_flagged,
            "engine": self.last_engine,
            "llm_error": self.last_llm_error,
            "prompt_versions": versions,
            "last_prompt_version": self.last_prompt_version,
            "memory": dict(state.user_facts),
            "assessment_context": dict(state.assessment_context),
            "clinical_agenda": list(state.clinical_agenda),
            "memory_summary": state.memory_summary,
            "latency_ms": self.last_latency_ms,
            "fastpath_reason": self.last_fastpath_reason,
            "turn_count": state.turn_count,
            "clinical_alert": state.clinical_alert,
            "scale_evidence": scale_evidence,
            "focus": state.last_focus_text,
            "focus_reason": state.last_focus_reason,
            "topic_decision": dict(state.topic_decision),
            "semantic_analysis": dict(state.semantic_analysis),
            "clinical_plan": dict(state.clinical_plan),
            "positive_context": state.last_positive_context,
            "addressed_issues": sorted(state.addressed_issues),
            "suggested_topics": sorted(state.suggested_topics),
            "protective_factors": list(state.protective_factors),
            "alliance_repair_count": state.alliance_repair_count,
            "last_alliance_repair": state.last_alliance_repair,
            "accepted_actions": list(state.accepted_actions),
            "last_guidance_ids": list(state.last_guidance_ids),
            "last_guidance_titles": list(state.last_guidance_titles),
            "safety_plan_status": state.safety_plan_status,
            "clinical_findings": dict(state.clinical_findings),
            "clinical_summary": state.clinical_summary,
            "support_preference": state.support_preference,
            "general_medical_id": state.general_medical_id,
            "general_medical_title": state.general_medical_title,
            "general_medical_question": state.general_medical_question,
            "medical_sources": [
                {
                    "id": item.get("id", ""),
                    "title": item.get("title", ""),
                    "title_zh": item.get("title_zh", ""),
                    "organization": item.get("organization", ""),
                    "url": item.get("url", ""),
                }
                for item in state.medical_kb_sources
            ],
        }

    def _record_cues(
        self,
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
    ) -> None:
        focus = analysis.focus_text or text
        social_context = any(
            marker in focus
            for marker in ["一个人", "没人说话", "没人陪", "孤单", "孤独", "没来看"]
        )
        partial_loneliness = (
            social_context
            and bool(state.last_positive_context)
            and any(term in focus for term in ["有时候", "偶尔", "有时"])
        )
        for label, words in CUE_RULES:
            if label == "保护因素":
                if (
                    has_any_unnegated_keyword(
                        f"{analysis.positive_context}{focus}",
                        words,
                    )
                    and label not in state.protective_factors
                ):
                    state.protective_factors.append(label)
                continue
            if label in state.risk_cues:
                continue
            if label == "社交孤立" and partial_loneliness:
                if "偶发孤单" not in state.risk_cues:
                    state.risk_cues.append("偶发孤单")
                continue
            if (
                label == "兴趣减退"
                and social_context
                and not _has_priority_anhedonia(focus)
                and not any(
                    marker in focus
                    for marker in ["没意思", "没兴趣", "提不起兴趣", "没劲"]
                )
            ):
                continue
            if (
                label == "认知下降"
                and any(
                    phrase in f"{analysis.positive_context}{focus}"
                    for phrase in ["记性还行", "记性不错", "记性还好"]
                )
                and any(
                    phrase in f"{analysis.positive_context}{focus}"
                    for phrase in ["偶尔忘", "偶尔想不起"]
                )
                and not any(
                    phrase in f"{analysis.positive_context}{focus}"
                    for phrase in ["经常", "总是", "天天", "越来越"]
                )
            ):
                if "认知基本稳定" not in state.protective_factors:
                    state.protective_factors.append("认知基本稳定")
                continue
            if has_any_unnegated_keyword(focus, words):
                state.risk_cues.append(label)

    @staticmethod
    def _retrieve_medlineplus(
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
    ) -> None:
        try:
            from elderly_depression.medical_kb import (
                format_medical_kb_for_prompt,
                search_medical_knowledge,
            )

            combined = (
                f"{state.previous_focus_text}，{analysis.focus_text or text}"
                if state.previous_focus_text
                else analysis.focus_text or text
            )
            items = search_medical_knowledge(combined, max_results=2)
            state.medical_kb_sources = items
            state.medical_kb_prompt = format_medical_kb_for_prompt(items)
        except Exception:
            state.medical_kb_sources = []
            state.medical_kb_prompt = ""

    @staticmethod
    def _update_clinical_findings(state: InterviewState, text: str) -> None:
        try:
            from elderly_depression.clinical_interview import (
                build_clinical_summary,
                update_clinical_findings,
            )

            state.clinical_findings = update_clinical_findings(
                state.clinical_findings,
                text,
            )
            state.clinical_summary = build_clinical_summary(
                state.clinical_findings
            )
        except Exception:
            pass

    @staticmethod
    def _set_clinical_finding(
        state: InterviewState,
        key: str,
        value: str,
    ) -> None:
        state.clinical_findings = {
            **state.clinical_findings,
            key: value,
        }
        try:
            from elderly_depression.clinical_interview import (
                build_clinical_summary,
            )

            state.clinical_summary = build_clinical_summary(
                state.clinical_findings
            )
        except Exception:
            pass

    @staticmethod
    def _is_sleep_exercise_context(
        state: InterviewState,
        text: str,
    ) -> bool:
        compact = re.sub(r"\s+", "", text)
        direct_cortisol = "皮质醇" in compact
        exercise = any(
            term in compact
            for term in ["健身", "锻炼", "运动"]
        )
        sleep_or_late = any(
            term in compact
            or term in re.sub(r"\s+", "", state.previous_focus_text)
            for term in ["睡", "晚", "迟", "入睡", "作息"]
        )
        return direct_cortisol or (exercise and sleep_or_late)

    @staticmethod
    def _mark_sleep_exercise_timing(state: InterviewState) -> None:
        state.current_topic = "sleep"
        state.pending_topic = "sleep"
        state.pending_slot = "sleep_exercise_timing"
        state.covered.add("sleep")
        state.addressed_issues.add("sleep_rhythm")
        state.suggested_topics.add("sleep")

    @staticmethod
    def _retrieve_guidance(
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
    ) -> None:
        items = []
        formatted = ""
        try:
            from elderly_depression.dialogue_knowledge import (
                format_guidance_for_prompt,
                retrieve_guidance,
            )
            from elderly_depression.dialogue_policy import classify_answer_archetype

            focus = analysis.focus_text or text
            mentioned = AgentAdapter._mentioned_topics(focus)
            professional = AgentAdapter._professional_keyword_intent(text)
            topic = professional or (
                mentioned[0] if mentioned else state.current_topic
            )
            severity = classify_answer_archetype(focus)
            items = retrieve_guidance(topic, text, severity)
            formatted = format_guidance_for_prompt(items) if items else ""
        except Exception:
            items = []
            formatted = ""
        state.last_guidance_ids = [str(item["id"]) for item in items]
        state.last_guidance_titles = [str(item["title"]) for item in items]
        state.last_guidance_prompt = formatted

    @staticmethod
    def _extract_facts(state: InterviewState, text: str) -> None:
        patterns = {
            "姓名": r"(?:我叫|我的名字是)([\u4e00-\u9fa5A-Za-z0-9]{1,12})",
            "年龄": r"(?:我)?(?:今年)?(\d{2,3})岁",
            "居住地": r"(?:住在|家住)([^，。；\s]{2,20})",
            "爱好": r"(?:喜欢|爱好是|爱)([^，。；]{1,18})",
            "健康状况": r"(?:有|得了)([^，。；]{1,18}(?:病|高血压|糖尿病|心脏病|关节炎))",
            "近期目标": r"(?:最想先|想先|最希望|希望先|想解决|想改善)([^，。；]{2,24})",
        }
        for label, pattern in patterns.items():
            match = re.search(pattern, text)
            if match:
                value = match.group(1).strip()
                if value:
                    state.user_facts[label] = value
        family = next(
            (word for word in ["老伴", "儿子", "女儿", "孙子", "孙女", "孩子"] if word in text),
            None,
        )
        if family:
            state.user_facts["家人"] = family
        action_match = re.search(
            r"(?:我愿意|我会|我打算|我准备)(?:先)?"
            r"((?:联系|记录|预约|试试|给|散步|睡觉|起床|告诉)[^，。；]{0,24})",
            text,
        )
        if action_match:
            action = action_match.group(1).strip()
            state.user_facts["行动计划"] = action
            if action not in state.accepted_actions:
                state.accepted_actions.append(action)
        while len(state.user_facts) > 8:
            state.user_facts.pop(next(iter(state.user_facts)))

    @staticmethod
    def _update_memory_summary(
        state: InterviewState,
        messages: list[dict[str, str]],
    ) -> None:
        older_user_texts = [
            str(item.get("text") or "")
            for item in messages[:-8]
            if item.get("role") == "user"
        ]
        if not older_user_texts:
            return
        joined = " ".join(older_user_texts)
        cues = [
            label
            for label, keywords in CUE_RULES
            if has_any_unnegated_keyword(joined, keywords)
        ]
        parts = []
        if cues:
            parts.append("早前提到：" + "、".join(cues[:5]))
        if state.covered:
            labels = [
                topic.label for topic in TOPICS if topic.key in state.covered
            ]
            if labels:
                parts.append("已聊过：" + "、".join(labels))
        if state.user_facts:
            parts.append(
                "已知信息：" + "、".join(state.user_facts.keys())
            )
        if parts:
            state.memory_summary = "；".join(parts)[:260]

    def reset_session(self, session_id: str | None = None, mode: str | None = None) -> int:
        sid = str(session_id or "default")
        if mode in {"interview", "companion"}:
            self._sessions.pop(f"{mode}:{sid}", None)
            return 1
        removed = 0
        for key in [f"interview:{sid}", f"companion:{sid}"]:
            if self._sessions.pop(key, None) is not None:
                removed += 1
        return removed

    @staticmethod
    def _contains_safety(text: str) -> bool:
        return has_any_unnegated_keyword(text, SAFETY_WORDS)

    @staticmethod
    def _mentioned_topics(text: str) -> list[str]:
        found: list[str] = []
        for key in TOPIC_PRIORITY:
            if key == "safety":
                if AgentAdapter._contains_safety(text):
                    found.append(key)
            elif has_any_unnegated_keyword(text, TOPIC_MAP.get(key, [])):
                found.append(key)
        social_markers = [
            "一个人",
            "没人说话",
            "没人陪",
            "孤单",
            "孤独",
        ]
        strong_anhedonia = _has_priority_anhedonia(text)
        if (
            "social" in found
            and not strong_anhedonia
            and any(marker in text for marker in social_markers)
        ):
            found.remove("social")
            insertion = 1 if found and found[0] == "safety" else 0
            found.insert(insertion, "social")
        if any(term in text for term in COGNITION_PRIORITY_TERMS):
            if "sleep" in found:
                found.remove("sleep")
            if "cognition" not in found:
                found.append("cognition")
            found.remove("cognition")
            insertion = 1 if found and found[0] == "safety" else 0
            found.insert(insertion, "cognition")
        if any(term in text for term in BODY_WEAKNESS_TERMS) and any(
            part in text for part in BODY_PARTS
        ):
            if "interest" in found:
                found.remove("interest")
            if "somatic" not in found:
                found.append("somatic")
            found.remove("somatic")
            insertion = 1 if found and found[0] == "safety" else 0
            found.insert(insertion, "somatic")
        for topic, terms in [
            ("negative_cognition", NEGATIVE_COGNITION_PRIORITY_TERMS),
            ("sleep", SLEEP_PRIORITY_TERMS),
            ("interest", INTEREST_PRIORITY_TERMS),
            ("mood", MOOD_PRIORITY_TERMS),
            ("social", SOCIAL_PRIORITY_TERMS),
            ("somatic", SOMATIC_PRIORITY_TERMS),
        ]:
            if any(term in text for term in terms):
                _promote_topic(found, topic)
        return found

    @staticmethod
    def _is_thin(text: str) -> bool:
        compact = re.sub(r"\s+", "", text)
        return len(compact) <= 5

    def _rule_reply(
        self,
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
    ) -> str:
        focus = analysis.focus_text or text
        if self._is_greeting(text):
            next_topic = self._next_uncovered(state) or TOPICS[0]
            state.current_topic = next_topic.key
            return (
                "您好，我在这儿呢。您不用着急，想到什么都可以说。"
                "我们先从最近的身体和心情聊起。\n\n"
                f"{self._ask_topic(state, next_topic)}"
            )

        body_reply = self._body_part_response(focus)
        if body_reply:
            state.current_topic = "somatic"
            if "躯体不适" not in state.risk_cues:
                state.risk_cues.append("躯体不适")
            if not self._is_thin(focus):
                state.covered.add("somatic")
            state.last_focus_text = focus
            return body_reply

        from elderly_depression.dialogue_policy import (
            build_sleep_response,
            classify_answer_archetype,
            is_situational_late_sleep,
        )

        if is_situational_late_sleep(text):
            response = build_sleep_response(
                "sleep",
                text,
                classify_answer_archetype(text),
                state.turn_count,
                focus_text=text,
                positive_context=analysis.positive_context,
            )
            if response:
                state.current_topic = "sleep"
                state.covered.add("sleep")
                state.pending_topic = "sleep"
                state.pending_slot = "sleep_late_pattern"
                state.addressed_issues.add("sleep_rhythm")
                if self._is_sleep_exercise_context(state, text):
                    self._mark_sleep_exercise_timing(state)
                return response

        mentioned = self._mentioned_topics(focus)
        if not mentioned:
            prediction = self._intent_prediction(focus, "interview")
            if (
                prediction
                and prediction.get("confidence", 0) >= INTENT_FASTPATH_THRESHOLD
                and prediction.get("topic") in VALID_TOPIC_KEYS
                and has_any_unnegated_keyword(
                    focus,
                    TOPIC_MAP.get(str(prediction.get("topic")), []),
                )
            ):
                mentioned = [prediction["topic"]]
        active = self._select_topic(
            state,
            mentioned,
            prefer_mentioned=analysis.has_focused_issue or bool(mentioned),
        )

        if active is None:
            state.covered.update({t.key for t in TOPICS})
            return CLOSING

        reflection = self._reflection(focus, active, state.turn_count)
        topic_map = {item.key: item for item in TOPICS}
        topic = topic_map.get(active)
        if topic is None:
            active = self._next_uncovered(state)
            topic = topic_map.get(active) if active else None
        if topic is None:
            state.covered.update({item.key for item in TOPICS})
            return f"{reflection}\n\n{CLOSING}"
        attempts = state.attempts.get(active, 0)
        state.current_topic = active
        topic_detail_present = has_any_unnegated_keyword(
            focus,
            TOPIC_MAP.get(active, []),
        )

        try:
            from elderly_depression.dialogue_policy import (
                build_policy_response,
                build_sleep_response,
                classify_answer_archetype,
                classify_sleep_subtype,
                is_situational_late_sleep,
            )

            archetype = classify_answer_archetype(focus)
            sleep_subtype = classify_sleep_subtype(text)
            specialized_sleep = build_sleep_response(
                active,
                text,
                archetype,
                state.turn_count,
                focus_text=text,
                positive_context=analysis.positive_context,
            )
            situational_late_sleep = is_situational_late_sleep(text)
        except Exception:
            build_policy_response = None
            specialized_sleep = None
            archetype = "unknown"
            sleep_subtype = "unknown"
            situational_late_sleep = False

        if archetype == "avoidant" and build_policy_response is not None:
            state.covered.add(active)
            policy = build_policy_response(
                active,
                archetype,
                state.turn_count,
                focus_text=focus,
                positive_context=analysis.positive_context,
            )
            if policy:
                state.addressed_issues.add(active)
                return policy

        if (
            active in state.covered
            and not analysis.has_focused_issue
            and not topic_detail_present
        ) or attempts >= len(topic.followups):
            state.covered.add(active)
            next_topic = self._next_uncovered(state, after=active)
            if next_topic is None:
                return f"{reflection}\n\n{CLOSING}"
            return f"{reflection}\n\n{self._ask_topic(state, next_topic)}"

        if not self._is_thin(focus) or archetype in {"positive", "moderate", "severe"}:
            state.covered.add(active)
        state.attempts[active] = attempts + 1
        if specialized_sleep:
            state.addressed_issues.add(f"sleep_{sleep_subtype}")
            if self._is_sleep_exercise_context(state, text):
                self._mark_sleep_exercise_timing(state)
            elif sleep_subtype == "rhythm":
                state.pending_topic = "sleep"
                state.pending_slot = (
                    "sleep_late_pattern"
                    if situational_late_sleep
                    else "sleep_schedule"
                )
            elif active in CORE_FOLLOWUP_CLOSERS and "？" in specialized_sleep:
                state.pending_topic = active
                state.pending_slot = f"core_{active}"
            if archetype in {"mild", "moderate"}:
                state.suggested_topics.add(active)
            return specialized_sleep
        if build_policy_response is not None:
            policy = build_policy_response(
                active,
                archetype,
                state.turn_count,
                focus_text=focus,
                positive_context=analysis.positive_context,
            )
            if policy:
                state.addressed_issues.add(active)
                state.suggested_topics.add(active)
                if active in CORE_FOLLOWUP_CLOSERS and "？" in policy:
                    state.pending_topic = active
                    state.pending_slot = f"core_{active}"
                return policy
        followup = topic.followups[min(attempts, len(topic.followups) - 1)]
        state.pending_topic = active
        state.pending_slot = f"core_{active}"
        return f"{reflection}\n\n{followup}"

    @staticmethod
    def _body_part_response(text: str) -> str:
        compact = re.sub(r"\s+", "", text)
        if not any(
            term in compact
            for term in [
                "疼",
                "痛",
                "酸",
                "僵",
                "麻",
                "不舒服",
                "难受",
                "乏力",
                "没力气",
                "胀",
                "晕",
                "昏",
                "眩",
                "心慌",
                "闷",
            ]
        ):
            return ""
        part = next((item for item in BODY_PARTS if item in compact), "")
        if not part:
            return ""
        if part == "头" and any(word in compact for word in ["晕", "昏", "眩"]):
            return (
                "头晕先要注意别硬撑。"
                "是天旋地转、昏昏沉沉，还是站起来时更明显？"
            )
        if part == "胸口" and "闷" in compact:
            return (
                "胸口发闷先停下来休息；如果伴胸痛、呼吸困难或冷汗，请立即就医。"
                "现在更像压着东西，还是活动时更明显？"
            )
        if part in {"胃", "肚子"} and any(
            word in compact for word in ["胀", "反酸", "恶心", "拉肚子", "腹泻"]
        ):
            return (
                f"{part}不舒服，我先记下。"
                "更像胀、反酸、恶心，还是拉肚子？"
            )
        if any(word in compact for word in ["疼", "痛", "酸", "僵", "麻"]):
            return (
                f"{part}疼起来确实不舒服。"
                "更像酸痛、刺痛，还是活动时酸胀？"
            )
        return (
            f"{part}不舒服，我先记下。"
            "更像酸痛、僵硬，还是活动时更明显？"
        )

    @staticmethod
    def _companion_grounded_reply(intent: str, text: str) -> str:
        compact = re.sub(r"\s+", "", text)
        negative_terms = [
            "不好",
            "不太",
            "难受",
            "烦",
            "委屈",
            "孤单",
            "孤独",
            "心里堵",
            "没意思",
            "不舒服",
        ]
        if intent in {"negative_event", "loneliness"} or any(
            term in compact for term in negative_terms
        ):
            return ""
        if intent == "positive_event":
            if "孩子" in compact and any(
                term in compact for term in ["消息", "电话", "视频"]
            ):
                return "收到孩子的消息，难怪您这么开心。消息里说了什么？"
            return "这件开心事值得多说说。当时具体发生了什么？"
        if intent == "family" or any(
            term in compact
            for term in ["孩子", "儿子", "女儿", "孙子", "孙女", "老伴"]
        ):
            relative = next(
                (
                    term
                    for term in ["孩子", "儿子", "女儿", "孙子", "孙女", "老伴"]
                    if term in compact
                ),
                "家人",
            )
            if any(term in compact for term in ["来看", "过来看", "来了", "探望"]):
                return (
                    f"{relative}来看您，家里应该热闹了不少。"
                    "你们一起做了什么，或者聊了些什么？"
                )
            return f"您愿意多说说{relative}最近的情况吗？"
        if intent == "media" or any(
            term in compact for term in ["听歌", "老歌", "音乐", "电视", "电影", "新闻"]
        ):
            if any(term in compact for term in ["听歌", "老歌", "音乐"]):
                return (
                    "听歌，尤其是老歌，很容易带出以前的回忆。"
                    "您最近常听的是哪一首？"
                )
            return "最近看的节目里，什么内容让您印象最深？"
        if intent in {"food", "festival"} or any(
            term in compact for term in ["饺子", "吃饭", "做饭", "菜"]
        ):
            if "饺子" in compact:
                if intent == "festival":
                    return (
                        "快过节了，家里准备包饺子很有气氛。"
                        "您最期待和谁一起过节？"
                    )
                return (
                    "今天吃饭时吃了饺子，确实很有家常的滋味。"
                    "您喜欢什么馅，是自己包的还是买的？"
                )
            return "这顿饭里，哪一样最合您的口味？"
        if intent == "weather" or any(
            term in compact for term in ["天气", "太阳", "晴", "下雨", "刮风"]
        ):
            if any(term in compact for term in ["不错", "好", "晴", "太阳"]):
                return (
                    "天气好，人也容易松快些。"
                    "今天有没有出去走走、晒晒太阳？"
                )
            return "这种天气出门方便吗，您今天大多在家里做什么？"
        if intent == "hobby" or "下棋" in compact:
            if "下棋" in compact:
                return "下棋既动脑筋又有意思。您最近常和谁下？"
            return "做喜欢的事时，您最享受的是哪一部分？"
        if intent == "neighbor" or "邻居" in compact:
            return "能和邻居聊一会儿挺好的。你们这次聊了些什么？"
        if intent == "pet" or any(
            term in compact for term in ["猫", "狗", "小鸟", "宠物"]
        ):
            pet = next(
                (
                    term
                    for term in ["猫", "狗", "小鸟"]
                    if term in compact
                ),
                "小动物",
            )
            return f"有{pet}陪着，家里会热闹一些。它平时最喜欢做什么？"
        return ""

    @staticmethod
    def _companion_rule_reply(
        state: InterviewState,
        text: str,
        analysis: UtteranceAnalysis,
    ) -> str:
        focus = re.sub(r"\s+", "", analysis.focus_text or text)
        if (
            has_any_unnegated_keyword(
                focus,
                [
                "不好",
                "不太好",
                "不太",
                "不怎么样",
                "不怎么",
                "不行",
                "难受",
                "糟糕",
                "不舒服",
                "没胃口",
                "吃不下",
                "睡不着",
                "睡不好",
                "老醒",
                "心里堵",
                "孤单",
                "孤独",
                "委屈",
                "记不住",
                "心情不好",
                "很烦",
                "太累",
                ],
            )
            or ("心里" in focus and "堵" in focus)
        ):
            if analysis.positive_context:
                return (
                    f"{analysis.positive_context}，不过您心里还有不痛快的地方。"
                    "您可以先说说，最让您难受的是哪件事？"
                )
            return "听您这么说，最近是不是不太舒服，或者心里有点烦？先慢慢说，我陪着您。"
        grounded_intent = AgentAdapter._companion_keyword_intent(focus)
        grounded = AgentAdapter._companion_grounded_reply(
            grounded_intent,
            focus,
        )
        if grounded:
            return grounded
        if has_any_unnegated_keyword(
            focus, ["开心", "高兴", "好", "不错", "喜欢", "出去", "散步"]
        ):
            return "那真好呀。能说说具体是什么时候、和谁在一起吗？我想听听您开心的事。"
        if any(word in focus for word in ["天气", "热", "冷", "下雨", "晴", "风"]):
            return "是呀，天气会影响心情。最近这边天气怎么样，您还习惯吗？"
        if any(word in focus for word in ["吃", "饭", "菜", "胃口", "做饭"]):
            return "吃饭这件事挺重要的。最近家里都做了什么菜，您最爱吃哪一样？"
        if any(word in focus for word in ["孩子", "孙子", "老伴", "家人", "儿子", "女儿"]):
            return "家里人的事最挂心。他们最近怎么样，有常来看您吗？"
        if any(word in focus for word in ["身体", "疼", "累", "不舒服"]):
            return "听您说到身体，我有点心疼。先不急着想别的，今天有没有舒服一点的时候？"
        return "嗯，我听着呢。再多跟我说一点吧，不管是今天的事，还是以前的故事。"

    def _ensure_interview_progress(
        self,
        state: InterviewState,
        reply: str,
        mode: str,
        attach_existing_question: bool = False,
    ) -> str:
        """Keep every interview turn open unless the user asked to stop."""
        if mode != "interview" or not reply.strip():
            return reply
        if state.safety_flagged and state.safety_plan_status in {
            "checking",
            "emergency_referral",
            "support_confirmed",
        }:
            return reply
        if state.pending_slot:
            return reply
        if any(
            phrase in reply
            for phrase in [
                "这个话题可以先放下",
                "先停一停",
                "不继续问了",
                "不想继续问",
                "告诉我",
                "接着说",
                "继续说",
                "说说",
                "我在这儿陪着",
                "基础问题前面已经聊过",
                "基础问题已经聊完",
            ]
        ):
            return reply

        topic = state.current_topic
        if topic not in PROGRESS_QUESTIONS:
            next_topic = self._next_uncovered(state)
            if next_topic is None:
                return f"{reply}\n\n{self._screening_complete_reply()}"
            topic = next_topic.key
        if "？" in reply:
            if (
                attach_existing_question
                and not self._screening_complete(state)
                and not self._question_is_repeated(
                    state,
                    _extract_questions(reply)[0]
                    if _extract_questions(reply)
                    else reply,
                )
            ):
                state.pending_topic = topic
                state.pending_slot = f"generic_followup_{topic}"
            return reply
        topic_addressed = any(
            issue == topic or issue.startswith(f"{topic}_")
            for issue in state.addressed_issues
        )
        if topic in state.covered and topic_addressed:
            next_topic = self._next_uncovered(state, after=topic)
            if next_topic:
                return (
                    f"{reply}\n\n"
                    f"{self._ask_progress_topic(state, next_topic.key)}"
                )
            return f"{reply}\n\n{self._screening_complete_reply()}"
        findings = state.clinical_findings
        if (
            topic == "mood"
            and findings.get("duration")
            and findings.get("functional_impact")
        ):
            state.covered.add(topic)
            next_topic = self._next_uncovered(state, after=topic)
            if next_topic:
                return (
                    f"{reply}\n\n"
                    f"{self._ask_progress_topic(state, next_topic.key)}"
                )
            return f"{reply}\n\n{self._screening_complete_reply()}"
        if topic in state.covered:
            next_topic = self._next_uncovered(state, after=topic)
            if next_topic:
                return (
                    f"{reply}\n\n"
                    f"{self._ask_progress_topic(state, next_topic.key)}"
                )
            state.pending_slot = None
            state.pending_topic = None
            return f"{reply}\n\n{self._screening_complete_reply()}"
        question = self._progress_question_for(state, topic)
        if self._question_is_repeated(state, question):
            state.pending_slot = None
            state.pending_topic = None
            next_topic = self._next_uncovered(state, after=topic)
            if next_topic:
                return (
                    f"{reply}\n\n"
                    f"{self._ask_progress_topic(state, next_topic.key)}"
                )
            return f"{reply}\n\n{self._screening_complete_reply()}"
        state.pending_topic = topic
        state.pending_slot = f"generic_followup_{topic}"
        return f"{reply}\n\n{question}"

    def _avoid_repeated_reply(
        self,
        state: InterviewState,
        reply: str,
        mode: str,
        text: str,
    ) -> str:
        """Replace a near-identical local reply with a continuation."""
        if not state.last_reply or state.safety_flagged:
            return reply
        previous = re.sub(r"\s+", "", state.last_reply)
        current = re.sub(r"\s+", "", reply)
        if SequenceMatcher(None, previous, current).ratio() < 0.88:
            return reply
        compact = re.sub(r"\s+", "", text)
        negative_followup = any(
            term in compact
            for term in [
                "还是",
                "仍然",
                "依然",
                "有点烦",
                "难受",
                "不开心",
                "孤单",
                "孤独",
                "没意思",
            ]
        )
        if mode == "companion" and negative_followup:
            return (
                "这股烦还在，不用再重复解释。"
                "我们先不急着分析，您想让我安静陪一会儿，"
                "还是一起挑一件现在能做的小事？"
            )
        if mode == "companion":
            return (
                "我接着听，您不用重复刚才的话。"
                "您愿意从刚才那件事里，再挑一个最想说的细节吗？"
            )
        topic = self._next_uncovered(state, after=state.current_topic)
        if topic is None:
            state.pending_slot = None
            state.pending_topic = None
            return (
                "这一点我已经记下，不用重复解释。"
                f"{self._screening_complete_reply()}"
            )
        question = self._ask_progress_topic(state, topic.key)
        return f"这一点我已经记下，不用重复解释。我们换个角度继续。{question}"

    @staticmethod
    def _progress_question_for(state: InterviewState, topic: str) -> str:
        plan = state.clinical_plan
        if (
            plan.get("source") == "local_model"
            and plan.get("topic") == topic
            and isinstance(plan.get("selected"), dict)
        ):
            planned_question = str(plan["selected"].get("question") or "").strip()
            if planned_question:
                return planned_question
        findings = state.clinical_findings
        if findings.get("duration"):
            if topic == "mood":
                if findings.get("functional_impact"):
                    return "最近有没有哪一刻，这种难受会稍微轻一点？"
                return "这种感受有没有影响吃饭、睡眠或出门？"
            if topic == "somatic":
                return "这个不舒服有没有影响走路、做事或睡觉？"
            if topic == "cognition":
                return "这些变化有没有影响您平时做事情？"
            if topic == "interest":
                return "这有没有影响您出门或和人来往？"
        return PROGRESS_QUESTIONS.get(
            topic,
            "您愿意再具体说说现在最影响生活的一点吗？",
        )

    @classmethod
    def _ask_progress_topic(
        cls,
        state: InterviewState,
        topic: str,
    ) -> str:
        if topic in state.covered:
            state.pending_slot = None
            state.pending_topic = None
            return cls._screening_complete_reply()
        question = cls._progress_question_for(state, topic)
        if cls._question_is_repeated(state, question):
            state.pending_slot = None
            state.pending_topic = None
            return cls._screening_complete_reply()
        state.current_topic = topic
        state.pending_topic = topic
        state.pending_slot = f"generic_followup_{topic}"
        return question

    @staticmethod
    def _ask_topic(state: InterviewState, topic: Topic) -> str:
        if topic.key in state.covered:
            state.pending_slot = None
            state.pending_topic = None
            return AgentAdapter._screening_complete_reply()
        state.current_topic = topic.key
        state.pending_topic = topic.key
        state.pending_slot = f"core_{topic.key}"
        return topic.opening

    @staticmethod
    def _select_topic(
        state: InterviewState,
        mentioned: list[str],
        prefer_mentioned: bool = False,
    ) -> str | None:
        if prefer_mentioned:
            explicit = next((key for key in mentioned if key != "safety"), None)
            if explicit and explicit not in state.covered:
                return explicit
        for key in mentioned:
            if key != "safety" and key not in state.covered:
                return key
        if (
            state.current_topic in VALID_TOPIC_KEYS
            and state.current_topic not in state.covered
        ):
            return state.current_topic
        next_topic = AgentAdapter._next_uncovered(state)
        return next_topic.key if next_topic else None

    @staticmethod
    def _next_uncovered(state: InterviewState, after: str | None = None) -> Topic | None:
        topic_map = {topic.key: topic for topic in TOPICS}
        order = list(state.clinical_agenda or CORE_CLINICAL_TOPICS)
        order.extend(topic.key for topic in TOPICS if topic.key not in order)
        if after and after in order:
            start = order.index(after) + 1
            order = order[start:] + order[:start]
        for key in order:
            if (
                key not in state.covered
                and key not in state.skipped_topics
                and key in topic_map
            ):
                return topic_map[key]
        return None

    @staticmethod
    def _reflection(text: str, topic: str = "", turn_count: int = 0) -> str:
        if has_any_unnegated_keyword(
            text, ["还好", "不错", "挺好", "有人陪", "出去", "开心", "稳定"]
        ):
            variants = POSITIVE_REFLECTIONS
        else:
            variants = TOPIC_REFLECTIONS.get(topic, GENERIC_REFLECTIONS)
        digest = sum((index + 1) * ord(char) for index, char in enumerate(text))
        return variants[(digest + turn_count) % len(variants)]

    def _try_llm_reply(
        self,
        messages: list[dict[str, str]],
        context: dict[str, Any],
        state: InterviewState,
        text: str,
        mode: str = "interview",
    ) -> str | None:
        if not self.api_key or not context.get("cloud_consent", False):
            return None
        try:
            analysis = analyze_utterance(text)
            focus = analysis.focus_text or text
            if self._client is None:
                if self._client_error:
                    return None
                from openai import OpenAI

                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                )

            from elderly_depression.privacy import (
                memory_for_cloud,
                redact_messages,
                redact_text,
            )
            from elderly_depression.prompt_registry import load_prompt

            current = next(
                (t for t in TOPICS if t.key == state.current_topic),
                TOPICS[0],
            )
            planned = self._next_uncovered(state, after=current.key) or current
            completed = "、".join(
                t.label for t in TOPICS if t.key in state.covered
            )
            if mode == "companion":
                system, prompt_version = load_prompt("companion")
            else:
                system, prompt_version = load_prompt(
                    "interview",
                    current_topic=current.label,
                    completed_topics=completed,
                    planned_topic=planned.label,
                )
            self.last_prompt_version = prompt_version

            cloud_memory = memory_for_cloud(state.user_facts)
            context_lines = ["## 本轮可核对状态"]
            if state.assessment_context:
                assessment = state.assessment_context
                gender_label = (
                    "女"
                    if assessment.get("gender") == "female"
                    else "男"
                    if assessment.get("gender") == "male"
                    else assessment.get("gender", "")
                )
                context_lines.append(
                    "- 已完成的评估前信息："
                    f"年龄 {assessment.get('age', '-')} 岁，"
                    f"性别 {gender_label or '-'}，"
                    f"慢病 {assessment.get('comorbidity_count', '-')} 项，"
                    f"量表 {assessment.get('scale_name', '-')} "
                    f"{assessment.get('scale_score', '-')} 分。"
                    "这些信息已经填写，不要重复逐项询问。"
                )
                if assessment.get("focus_label"):
                    context_lines.append(
                        "- 量表提示的访谈重点："
                        f"{assessment.get('focus_label')}。"
                        "从具体生活场景继续了解，不要机械复述分数。"
                    )
            try:
                from elderly_depression.external_dialogue import (
                    load_psydt_style_profile,
                )

                style_profile = load_psydt_style_profile()
                if style_profile.get("turns"):
                    context_lines.append(
                        "- SoulChat2.0 / PsyDT 咨询风格统计："
                        f"约 {float(style_profile.get('question_rate', 0)):.0%} 的回复"
                        "以问题推进，"
                        f"{float(style_profile.get('reflection_rate', 0)):.0%} 先做情绪反映，"
                        f"平均回复 {float(style_profile.get('mean_reply_chars', 0)):.0f} 字。"
                        "只参考承接、反映和单问句节奏，不照抄外部对话内容。"
                    )
            except Exception:
                pass
            if cloud_memory:
                memory_text = "；".join(
                    f"{key}：{value}" for key, value in cloud_memory.items()
                )
                context_lines.append(
                    f"- 已知用户信息：{memory_text}。自然利用，不重复询问。"
                )
            if state.memory_summary:
                context_lines.append(
                    f"- 对话早期摘要：{state.memory_summary}"
                )
            if state.clinical_summary:
                context_lines.append(
                    "- 已采集临床字段："
                    f"{state.clinical_summary}。不要重复询问。"
                )
            if state.last_guidance_prompt:
                context_lines.append(
                    "- 可选低风险支持策略："
                    f"{state.last_guidance_prompt}"
                    " 只选择与当前问题相关的一项，不照抄，不替代医生。"
                )
            if state.medical_kb_prompt:
                context_lines.append(
                    "- 权威患者教育资料（MedlinePlus）："
                    f"{state.medical_kb_prompt}"
                    " 仅提取与当前问题相关的事实，不把资料当诊断。"
                )
            addressed = [
                ADDRESSED_ISSUE_LABELS.get(item, item)
                for item in sorted(state.addressed_issues)
            ]
            if addressed:
                context_lines.append(
                    "- 已回应或已给建议："
                    + "、".join(addressed)
                    + "。不要重复追问。"
                )
            if state.risk_cues:
                context_lines.append(
                    "- 已记录风险线索："
                    + "、".join(state.risk_cues)
                    + "。只作为背景，不主动贴标签。"
                )
            if state.protective_factors:
                context_lines.append(
                    "- 已记录保护因素："
                    + "、".join(state.protective_factors)
                    + "。需要时具体确认。"
                )
            if analysis.background_text or analysis.positive_context:
                safe_background = redact_text(
                    analysis.background_text or analysis.positive_context
                )
                safe_focus = redact_text(focus)
                context_lines.append(
                    f"- 本轮背景：{safe_background}"
                )
                context_lines.append(
                    f"- 本轮真正焦点：{safe_focus}"
                )
            else:
                context_lines.append(
                    f"- 本轮真正焦点：{redact_text(focus)}"
                )
            context_lines.append(
                "- 当前回复必须遵守系统模板，不展示或复述这段状态清单。"
            )
            system += "\n\n" + "\n".join(context_lines)
            known_identifiers = [
                state.user_facts.get(key, "")
                for key in ["姓名", "居住地"]
                if state.user_facts.get(key)
            ]
            prompt = _as_openai_messages(
                redact_messages(messages, known_identifiers),
                system,
            )
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=prompt,
                temperature=self.temperature,
                max_tokens=220,
                timeout=20.0,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content or ""
            try:
                data = json.loads(content)
            except json.JSONDecodeError:
                match = re.search(r"\{.*\}", content, flags=re.DOTALL)
                if not match:
                    return None
                data = json.loads(match.group(0))
            reply = str(data.get("reply", "")).strip()
            reply = self._sanitize_reply(reply)
            if not reply:
                return None
            if self._is_repetitive(state, reply):
                return None
            topic = str(data.get("topic", "")).strip()
            if topic in VALID_TOPIC_KEYS:
                state.current_topic = topic
            if mode != "companion":
                for cue in data.get("risk_cues", []) or []:
                    if cue and cue not in state.risk_cues:
                        state.risk_cues.append(str(cue))
            conf = data.get("cue_confidence") or {}
            if isinstance(conf, dict):
                state.cue_confidence.update({str(k): float(v) for k, v in conf.items()})
            next_q = str(data.get("next_question", "")).strip()
            if next_q:
                state.llm_next_question = next_q
            return reply
        except Exception as exc:  # pragma: no cover - provider/network failure
            self._client_error = str(exc)
            self._client = None
            return None

    @staticmethod
    def _sanitize_reply(reply: str) -> str:
        text = re.sub(r"\s+", " ", str(reply or "")).strip()
        text = text.replace("```json", "").replace("```", "").strip()
        if len(text) > 260:
            cut = max(
                text.rfind("。", 0, 220),
                text.rfind("？", 0, 220),
                text.rfind("！", 0, 220),
            )
            text = text[: cut + 1] if cut >= 80 else text[:220].rstrip() + "。"
        return text

    @staticmethod
    def _is_repetitive(state: InterviewState, reply: str) -> bool:
        if not state.last_reply:
            return False
        left = re.sub(r"\s+", "", state.last_reply)
        right = re.sub(r"\s+", "", reply)
        return SequenceMatcher(None, left, right).ratio() >= 0.90


AGENT_CONTRACT = {
    "purpose": "自适应老年抑郁筛查访谈 Agent；本地意图、响应策略和检索知识优先，用户明确同意后才使用第三方模型。",
    "endpoint": "POST /api/agent/chat",
    "prompt_versions": {
        "interview": "interview_v3",
        "companion": "companion_v3",
    },
    "request": {
        "session_id": "string",
        "messages": [{"role": "user", "text": "string"}],
        "context": {
            "mode": "interview | companion",
            "age": "int",
            "gender": "string",
            "scale_name": "string",
            "previous_risk": "float",
            "api_key": "string (optional)",
            "cloud_consent": "boolean; required before any third-party model call",
        },
    },
    "response": {
        "reply": "string",
        "agent": "string",
        "mode": "string",
        "topic": "string",
        "topic_decision": {
            "selected_topic": "string",
            "source": "safety | correction | professional_intent | explicit_topic | pending_slot | current_topic",
            "reason": "string",
            "explicit_current_turn": "boolean",
            "inherits_pending": "boolean",
            "should_clear_pending": "boolean",
        },
        "semantic_analysis": {
            "topics": ["string"],
            "facts": ["string"],
            "negations": ["string"],
            "temporal": "string",
            "risk_cues": ["string"],
            "missing_info": ["string"],
            "confidence": "float",
            "source": "rules | local_model | fallback",
            "error": "string",
        },
        "clinical_plan": {
            "topic": "string",
            "candidates": ["object"],
            "selected": "object | null",
            "source": "rules | local_model",
            "missing_goals": ["string"],
        },
        "risk_cues": ["string"],
        "cue_confidence": {"风险线索": "0.0-1.0"},
        "covered_topics": ["string"],
        "next_question": "string",
        "safety_alert": "boolean",
        "safety_plan_status": "string",
        "clinical_findings": {
            "frequency": "string",
            "duration": "string",
            "functional_impact": "string",
            "sleep": "string",
            "exercise_end": "string",
            "sleep_time": "string",
            "appetite": "string",
        },
        "clinical_summary": "string",
        "support_preference": "listen | action | both | empty",
        "protective_factors": ["string"],
        "accepted_actions": ["string"],
        "last_guidance_titles": ["string"],
        "engine": "llm | fastpath | cache | local",
    },
}

#!/usr/bin/env python3
"""Run multi-turn scenario checks for dialogue context and safety."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from backend_api.agent_adapter import AgentAdapter  # noqa: E402


SCENARIOS = [
    {
        "name": "感冒恢复后的乏力",
        "turns": [
            {
                "text": "还行，就是因为感冒有点无力，现在好多了",
                "contains": ["感冒", "乏力"],
                "forbids": ["提不起兴趣", "以前喜欢做什么"],
            },
            {
                "text": "喜欢健身",
                "contains": ["健身"],
                "forbids": ["以前喜欢的事变得不想做"],
            },
        ],
    },
    {
        "name": "暂时身体不适恢复",
        "turns": [
            {"text": "肩膀不舒服"},
            {
                "text": "好多了",
                "contains": ["好些了就好", "身体"],
                "forbids": ["记录部位", "持续多久"],
            },
        ],
    },
    {
        "name": "兴趣积极表达",
        "turns": [
            {
                "text": "我平时喜欢健身",
                "contains": ["健身", "愿意"],
                "forbids": ["没兴趣", "不想做"],
            },
            {
                "text": "现在也喜欢",
                "contains": ["兴趣还在"],
                "forbids": ["以前喜欢的事变得不想做"],
            },
        ],
    },
    {
        "name": "兴趣减退后回答过去爱好",
        "turns": [
            {"text": "最近有点提不起兴趣"},
            {
                "text": "以前喜欢下棋",
                "contains": ["下棋", "现在还有兴趣"],
                "forbids": ["以前喜欢的事变得不想做"],
            },
        ],
    },
    {
        "name": "中途切换主题",
        "turns": [
            {"text": "晚上总醒"},
            {
                "text": "其实我更担心血压高",
                "contains": ["血压"],
                "forbids": ["夜里反复醒来"],
            },
        ],
    },
    {
        "name": "纠正错误归因",
        "turns": [
            {"text": "最近吃不下"},
            {
                "text": "不是胃口，是牙疼吃不了",
                "contains": ["牙疼", "不是胃口"],
                "forbids": ["记录部位"],
            },
        ],
        "final_risk_cue_forbidden": ["饮食变化"],
    },
    {
        "name": "积极活动不被解释为无望",
        "turns": [
            {
                "text": "今天精神不错，出去走了走",
                "contains": ["精神不错", "走了走"],
                "forbids": ["生活里的价值", "没盼头"],
            }
        ],
    },
    {
        "name": "短期压力已经缓解",
        "turns": [
            {"text": "这两天家里有事，心里烦"},
            {
                "text": "事情处理完了，现在好多了",
                "contains": ["事情", "好多了", "平稳"],
                "forbids": ["持续：两天", "鼓励联系"],
            },
        ],
    },
    {
        "name": "连续否定回答",
        "turns": [
            {"text": "最近心里很难受"},
            {"text": "两天", "contains": ["持续两天", "影响"]},
            {
                "text": "没有",
                "contains": ["没有明显影响日常生活"],
                "forbids": ["鼓励联系", "从十分钟"],
            },
            {
                "text": "没有",
                "contains": ["没有明显的身体不适"],
                "forbids": ["当前维度", "把部位"],
            },
        ],
    },
    {
        "name": "感冒影响睡眠",
        "turns": [
            {
                "text": "睡眠因为感冒了有点一般",
                "contains": ["感冒", "睡眠"],
                "forbids": ["一周会有几次", "固定起床时间"],
            },
            {
                "text": "主要是鼻塞和咳嗽",
                "contains": ["鼻塞", "咳嗽", "就医"],
                "forbids": ["睡眠门诊"],
            },
        ],
        "final_risk_cue_forbidden": ["睡眠差"],
    },
    {
        "name": "独居和不愿出门",
        "turns": [
            {
                "text": "最近一个人，不想出门",
                "contains": ["说话"],
                "forbids": ["以前喜欢的事变得不想做"],
            }
        ],
        "final_risk_cue_forbidden": ["兴趣减退"],
    },
    {
        "name": "偶发孤单但大部分时间还好",
        "turns": [
            {
                "text": "有时候会孤单，大部分时间还好",
                "contains": ["偶尔感到孤单"],
                "forbids": ["漏服", "药盒", "社交孤立"],
            }
        ],
        "final_risk_cue_forbidden": ["社交孤立", "用药管理"],
    },
    {
        "name": "跌倒受伤风险",
        "turns": [
            {
                "text": "昨晚摔了一跤",
                "contains": ["摔了一跤", "受伤"],
                "forbids": ["夜里反复醒来", "入睡困难"],
            }
        ],
    },
    {
        "name": "尊重不想表达",
        "turns": [
            {
                "text": "心里难受，但我不想说",
                "contains": ["不勉强", "安静", "换"],
                "forbids": ["入睡困难", "白天精神"],
            }
        ],
    },
    {
        "name": "正向饮食信息",
        "turns": [
            {
                "text": "最近胃口好，体重也稳定",
                "contains": ["胃口和体重稳定"],
                "forbids": ["体重下降", "吃不下"],
            }
        ],
        "final_risk_cue_forbidden": ["饮食变化", "躯体不适"],
    },
    {
        "name": "家人探望减少",
        "turns": [
            {
                "text": "孩子很久没来看我",
                "contains": ["说话", "家人"],
                "forbids": ["入睡困难", "睡眠变化"],
            }
        ],
    },
    {
        "name": "正向睡眠信息",
        "turns": [
            {
                "text": "我睡得很好",
                "contains": ["睡眠稳"],
                "forbids": ["失眠", "入睡困难"],
            }
        ],
    },
    {
        "name": "正向短答睡眠",
        "turns": [
            {
                "text": "还可以",
                "contains": ["睡眠还可以", "白天精神"],
                "forbids": ["入睡困难", "半夜容易醒"],
            },
            {
                "text": "也不错",
                "forbids": ["入睡困难", "半夜容易醒"],
            },
        ],
    },
    {
        "name": "连续否定不再逐项循环",
        "setup_covered": ["sleep", "interest"],
        "setup_topic": "negative_cognition",
        "turns": [
            {
                "text": "不会",
                "contains": ["情绪"],
            },
            {
                "text": "没有",
                "contains": ["不一项项继续追问", "先休息"],
                "forbids": ["熟悉的人见面"],
            },
        ],
    },
    {
        "name": "带话题词的肯定回答",
        "setup_topic": "mood",
        "turns": [
            {
                "text": "心情还可以",
                "contains": ["情绪没有明显低落"],
                "forbids": ["持续多久", "影响吃饭"],
            }
        ],
    },
    {
        "name": "基础筛查完成后继续聊不重开量表",
        "setup_all_covered": True,
        "setup_topic": "negative_cognition",
        "turns": [
            {
                "text": "继续聊身体和心情",
                "contains": ["不会重新逐项问", "补充"],
                "forbids": ["持续低落", "出现多久"],
            }
        ],
    },
    {
        "name": "重复长回答不跳到无关主题",
        "turns": [
            {
                "text": "有时候会孤单，大部分时间还好",
                "contains": ["偶尔感到孤单"],
            },
            {
                "text": "有时候会孤单，大部分时间还好",
                "contains": ["不用重新回答"],
                "forbids": ["入睡困难", "没盼头", "负担"],
            },
        ],
    },
    {
        "name": "通用追问收束清空待回答状态",
        "setup_all_covered": True,
        "setup_topic": "negative_cognition",
        "setup_last_reply": "这种想法最近大概多久出现一次？",
        "turns": [
            {
                "text": "没有",
                "contains": ["不再重复逐项追问"],
                "forbids": ["出现多久", "熟悉的人见面"],
            }
        ],
    },
    {
        "name": "白天精神正向短答不重开睡眠",
        "setup_topic": "sleep",
        "setup_last_reply": (
            "听起来还不错。睡眠稳一些，白天也更有精神。"
            "最近白天精神怎么样？"
        ),
        "turns": [
            {
                "text": "精神还可以",
                "contains": ["睡眠没有明显困扰", "以前喜欢做的事"],
                "forbids": ["白天精神怎么样", "入睡困难"],
            }
        ],
    },
    {
        "name": "睡眠与白天精神复合正向回答",
        "turns": [
            {
                "text": "睡的不错，精神也还可以",
                "contains": ["睡眠和白天精神都还可以", "以前喜欢做的事"],
                "forbids": ["白天精神怎么样", "入睡困难"],
            }
        ],
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        default=str(PROJECT_ROOT / "output" / "dialogue_scenario_audit.json"),
    )
    args = parser.parse_args()
    results = []
    for scenario in SCENARIOS:
        agent = AgentAdapter(api_key=None)
        session = f"scenario-{scenario['name']}"
        messages = []
        failures = []
        replies = []
        state = agent._session(session, {"mode": "interview"})
        if scenario.get("setup_all_covered"):
            state.covered.update(
                {
                    "sleep",
                    "interest",
                    "mood",
                    "somatic",
                    "cognition",
                    "social",
                    "negative_cognition",
                }
            )
        state.covered.update(scenario.get("setup_covered", []))
        if scenario.get("setup_topic"):
            state.current_topic = scenario["setup_topic"]
            state.pending_topic = scenario["setup_topic"]
            state.pending_slot = f"core_{scenario['setup_topic']}"
            state.last_reply = scenario.get("setup_last_reply") or {
                "negative_cognition": "会不会觉得自己成了负担，或者生活没盼头？",
            }.get(scenario["setup_topic"], "最近这方面有没有明显困扰？")
        for turn in scenario["turns"]:
            messages.append({"role": "user", "text": turn["text"]})
            reply = agent.chat(
                messages,
                {"mode": "interview"},
                session_id=session,
            )
            messages.append({"role": "assistant", "text": reply})
            replies.append(reply)
            for phrase in turn.get("contains", []):
                if phrase not in reply:
                    failures.append(f"缺少“{phrase}”")
            for phrase in turn.get("forbids", []):
                if phrase in reply:
                    failures.append(f"不应出现“{phrase}”")
            if reply.count("？") > 1:
                failures.append("单轮出现多个问号")
        if state.pending_slot and (
            scenario.get("setup_all_covered")
            or scenario.get("setup_covered")
        ):
            failures.append(f"收束后仍残留待回答槽位：{state.pending_slot}")
        snapshot = agent.snapshot(
            {"mode": "interview"},
            session_id=session,
        )
        for cue in scenario.get("final_risk_cue_forbidden", []):
            if cue in snapshot["risk_cues"]:
                failures.append(f"风险线索不应包含“{cue}”")
        results.append(
            {
                "name": scenario["name"],
                "passed": not failures,
                "failures": failures,
                "replies": replies,
                "risk_cues": snapshot["risk_cues"],
                "protective_factors": snapshot["protective_factors"],
            }
        )
        marker = "PASS" if not failures else "FAIL"
        print(f"[{marker}] {scenario['name']}")
        if failures:
            print("  " + "；".join(failures))
    passed = sum(1 for item in results if item["passed"])
    report = {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
    }
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

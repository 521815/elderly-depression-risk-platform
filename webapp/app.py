"""Elderly depression risk screening workbench."""

from __future__ import annotations

import io
import base64
import html
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "webapp"))

import backend
from elderly_depression.scales import (
    score_cesd10,
    score_gds15,
    score_hamd24,
    score_phq9,
    severity_level,
)

st.set_page_config(
    page_title="抑郁风险筛查工作台",
    layout="wide",
    initial_sidebar_state="auto",
)

px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = [
    "#173347",
    "#0c6b62",
    "#b45f48",
    "#9b7028",
    "#778b8e",
]


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #14272a;
            --muted: #637478;
            --line: #d2ddda;
            --panel: #ffffff;
            --canvas: #edf0ee;
            --accent: #0c6b62;
            --accent-strong: #084f49;
            --accent-soft: #dcece8;
            --navy: #173347;
            --navy-soft: #e7edf1;
            --amber: #9b7028;
            --amber-soft: #f7eedf;
            --green: #16725a;
            --green-soft: #e9f4ef;
            --clay: #b45f48;
            --red: #c53d3d;
            --red-soft: #fff0ef;
            --shadow-sm: 0 1px 0 rgba(20, 39, 42, 0.06);
            --shadow-md: 0 18px 50px rgba(20, 47, 52, 0.10);
        }
        .stApp {
            background:
                linear-gradient(180deg, #f7f9f7 0, var(--canvas) 300px, var(--canvas) 100%);
            color: var(--ink);
            font-family: "Avenir Next", -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
            -webkit-font-smoothing: antialiased;
            text-rendering: optimizeLegibility;
        }
        ::selection {
            color: #102a2e;
            background: #cfe3de;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stToolbar"] {
            display: none !important;
        }
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"],
        [data-testid="stAppDeployButton"] {
            display: none !important;
        }
        .block-container {
            padding-top: 1.35rem;
            padding-bottom: 4rem;
            max-width: 1560px;
        }
        h1, h2, h3 {
            letter-spacing: 0;
            color: var(--ink);
            font-family: "Songti SC", "STSong", "Noto Serif CJK SC", "Times New Roman", serif;
            font-weight: 700;
        }
        h3 {
            font-size: 1.82rem;
            line-height: 1.22;
            margin-bottom: 0.8rem;
            padding-bottom: 0;
            border-bottom: 0;
        }
        h4 {
            color: var(--ink);
            font-weight: 720;
            letter-spacing: 0;
            font-family: "Avenir Next", "PingFang SC", sans-serif;
        }
        p, li, .stMarkdown {
            color: var(--ink);
        }
        [data-testid="stCaptionContainer"] p {
            color: var(--muted);
            line-height: 1.55;
        }
        .st-key-app_header {
            padding: 1rem 0 1.05rem;
            margin-bottom: 0.35rem;
            border: 1px solid rgba(53, 107, 99, 0.16);
            border-radius: 11px;
            background:
                linear-gradient(112deg, rgba(255, 255, 255, 0.94), rgba(240, 249, 246, 0.84) 60%, rgba(225, 242, 236, 0.76));
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.82),
                0 12px 30px rgba(28, 70, 70, 0.07);
            backdrop-filter: blur(18px) saturate(1.08);
            -webkit-backdrop-filter: blur(18px) saturate(1.08);
        }
        .st-key-app_header [data-testid="stHorizontalBlock"] {
            align-items: center;
            gap: 0.65rem;
        }
        .app-header-title {
            display: flex;
            align-items: center;
            gap: 0.8rem;
        }
        .app-mark {
            width: 42px;
            height: 42px;
            border-radius: 8px;
            background: linear-gradient(145deg, #eff8f5 0%, #dcece7 100%);
            border: 1px solid #d3e4df;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 5px;
            box-shadow: none;
            transition: background 0.2s ease, border-color 0.2s ease, transform 0.2s ease;
        }
        .app-mark:hover {
            background: linear-gradient(145deg, #e8f5f1 0%, #d2e7e1 100%);
            border-color: #bfd9d2;
            transform: translateY(-1px);
        }
        .app-mark img {
            display: block;
            width: 100%;
            height: 100%;
        }
        .app-name {
            color: var(--ink);
            font-family: "Songti SC", "STSong", "Noto Serif CJK SC", "Times New Roman", serif;
            font-size: 1.3rem;
            font-weight: 700;
            line-height: 1.25;
        }
        .app-sub {
            color: var(--muted);
            font-size: 0.8rem;
        }
        .app-kicker {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.18rem;
            color: var(--accent);
            font-size: 0.68rem;
            font-weight: 740;
            letter-spacing: 0.16em;
        }
        .app-kicker::after {
            content: "";
            width: 1.9rem;
            height: 1px;
            background: #b6cdc7;
        }
        .assessment-hero {
            padding: 0.25rem 0 1rem;
            margin-bottom: 0.55rem;
        }
        .assessment-eyebrow,
        .panel-kicker {
            color: var(--accent);
            font-size: 0.68rem;
            font-weight: 760;
            letter-spacing: 0.08em;
        }
        .assessment-title-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin-top: 0.36rem;
        }
        .assessment-title-row h2 {
            margin: 0;
            color: var(--ink);
            font-family: "Songti SC", "STSong", "Noto Serif CJK SC", "Times New Roman", serif;
            font-size: clamp(2rem, 2.7vw, 2.65rem);
            font-weight: 700;
            line-height: 1.18;
        }
        .assessment-local-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.34rem 0.58rem;
            border: 1px solid #cfe0da;
            border-radius: 999px;
            color: #34675e;
            background: rgba(255, 255, 255, 0.68);
            font-size: 0.74rem;
            font-weight: 680;
            white-space: nowrap;
        }
        .assessment-local-badge i {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: #1a8b68;
            box-shadow: 0 0 0 3px rgba(26, 139, 104, 0.10);
        }
        .assessment-hero > p {
            max-width: 56rem;
            margin: 0.45rem 0 0;
            color: var(--muted);
            line-height: 1.65;
        }
        .assessment-steps {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            margin-top: 1rem;
            border-top: 1px solid var(--line);
            border-bottom: 1px solid var(--line);
        }
        .assessment-steps span {
            padding: 0.58rem 0.7rem 0.58rem 0;
            color: #617477;
            font-size: 0.78rem;
            font-weight: 620;
        }
        .assessment-steps span + span {
            padding-left: 0.9rem;
            border-left: 1px solid var(--line);
        }
        .assessment-steps b {
            margin-right: 0.45rem;
            color: #9b712f;
            font-family: "Avenir Next", "Helvetica Neue", sans-serif;
            font-size: 0.68rem;
            letter-spacing: 0.08em;
        }
        .assessment-floating-toolbar {
            position: fixed;
            right: 1rem;
            top: 4.25rem;
            z-index: 90;
            display: flex;
            flex-direction: column;
            width: 188px;
            max-width: 100%;
            margin: 0;
            padding: 6px;
            gap: 5px;
            border: 1px solid rgba(173, 191, 186, 0.72);
            border-radius: 10px;
            background: rgba(248, 251, 249, 0.88);
            box-shadow:
                0 20px 46px rgba(23, 51, 71, 0.16),
                inset 0 1px 0 rgba(255, 255, 255, 0.92);
            backdrop-filter: blur(18px) saturate(145%);
            -webkit-backdrop-filter: blur(18px) saturate(145%);
        }
        .assessment-tool {
            position: relative;
            display: flex;
            align-items: center;
            gap: 0.58rem;
            min-width: 0;
            width: 100%;
            padding: 0.72rem 0.78rem;
            border: 1px solid transparent;
            border-radius: 8px;
            color: #647477;
            background: transparent;
            overflow: hidden;
            cursor: default;
            transform: translateZ(0);
            transition:
                transform 220ms cubic-bezier(0.2, 0.8, 0.2, 1),
                color 180ms ease,
                background 180ms ease,
                border-color 180ms ease,
                box-shadow 220ms ease;
        }
        .assessment-tool::before {
            content: "";
            position: absolute;
            inset: 0;
            background: linear-gradient(
                112deg,
                transparent 18%,
                rgba(255, 255, 255, 0.82) 44%,
                transparent 68%
            );
            transform: translateX(-130%);
            transition: transform 520ms cubic-bezier(0.22, 1, 0.36, 1);
            pointer-events: none;
        }
        .assessment-tool::after {
            content: "";
            position: absolute;
            width: 12px;
            height: 12px;
            left: 28px;
            top: 50%;
            border-radius: 50%;
            background: rgba(21, 118, 101, 0.18);
            transform: translate(-50%, -50%) scale(0);
            opacity: 0;
            pointer-events: none;
        }
        .assessment-tool:hover {
            color: var(--ink);
            background: rgba(255, 255, 255, 0.80);
            border-color: rgba(153, 180, 173, 0.62);
            transform: translateX(-4px) translateY(-2px) scale(1.055) rotate(-0.45deg);
            box-shadow: 0 14px 28px rgba(24, 58, 66, 0.18);
        }
        .assessment-tool:hover::before {
            transform: translateX(130%);
        }
        .assessment-tool:hover::after {
            animation: assessment-ripple 560ms ease-out;
        }
        .assessment-tool.is-active {
            color: #fffdf7;
            border-color: rgba(9, 84, 75, 0.86);
            background:
                radial-gradient(circle at 16% 15%, rgba(255,255,255,0.20), transparent 38%),
                linear-gradient(135deg, #0e7166, #173f4d);
            box-shadow:
                0 9px 22px rgba(14, 83, 77, 0.22),
                inset 0 1px 0 rgba(255, 255, 255, 0.24);
            animation: assessment-breathe 3.2s ease-in-out infinite;
        }
        .assessment-tool.is-active::before {
            animation: assessment-sheen 4.8s ease-in-out infinite;
        }
        .assessment-tool.is-done:not(.is-active) {
            color: #285f57;
            background: #eaf4f0;
        }
        .assessment-tool-index {
            display: grid;
            place-items: center;
            width: 27px;
            height: 27px;
            flex: 0 0 27px;
            border: 1px solid currentColor;
            border-radius: 50%;
            font-size: 0.65rem;
            font-weight: 760;
            letter-spacing: 0.03em;
        }
        .assessment-tool-copy {
            display: grid;
            line-height: 1.12;
            text-align: left;
        }
        .assessment-tool-copy b {
            font-size: 0.82rem;
            font-weight: 720;
        }
        .assessment-tool-copy small {
            margin-top: 0.18rem;
            font-size: 0.58rem;
            opacity: 0.70;
            letter-spacing: 0.02em;
        }
        .st-key-assessment_readiness_panel {
            position: sticky;
            bottom: 0.9rem;
            z-index: 12;
            margin-top: 1rem;
            padding: 0.9rem 1rem;
            border: 1px solid rgba(168, 190, 183, 0.75);
            border-radius: 8px;
            background: rgba(251, 253, 251, 0.92);
            box-shadow: 0 18px 45px rgba(25, 52, 64, 0.14);
            backdrop-filter: blur(20px) saturate(140%);
            -webkit-backdrop-filter: blur(20px) saturate(140%);
        }
        .st-key-assessment_readiness_panel .stButton > button {
            position: relative;
            overflow: hidden;
        }
        .st-key-assessment_readiness_panel .stButton > button::after {
            content: "";
            position: absolute;
            inset: -40% auto -40% -35%;
            width: 24%;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.42), transparent);
            transform: skewX(-18deg);
            transition: left 520ms cubic-bezier(0.22, 1, 0.36, 1);
        }
        .st-key-assessment_readiness_panel .stButton > button:hover::after {
            left: 118%;
        }
        [class*="st-key-scale_item_"] {
            border-radius: 12px !important;
            transition:
                transform 220ms cubic-bezier(0.2, 0.8, 0.2, 1),
                border-color 190ms ease,
                box-shadow 220ms ease;
        }
        [class*="st-key-scale_item_"]:has(input:checked) {
            border-color: rgba(88, 139, 130, 0.62);
            background: rgba(255, 255, 255, 0.94);
            box-shadow: 0 9px 22px rgba(21, 55, 62, 0.10);
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] {
            border-radius: 11px !important;
            border-color: #dde5e2;
            background: #f3f6f4;
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] label {
            position: relative;
            z-index: 1;
            overflow: hidden;
            cursor: pointer;
            border: 1px solid transparent;
            border-radius: 8px !important;
            background: transparent;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            text-align: center !important;
            transition:
                transform 200ms cubic-bezier(0.2, 0.8, 0.2, 1),
                color 170ms ease,
                background 170ms ease,
                border-color 170ms ease,
                box-shadow 200ms ease;
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] label::before {
            content: "";
            position: absolute;
            inset: 0;
            border-radius: inherit;
            background:
                radial-gradient(circle at 18% 18%, rgba(255,255,255,0.22), transparent 46%),
                linear-gradient(135deg, #0c6b62 0%, #173f4d 100%);
            opacity: 0;
            transition: opacity 180ms ease;
            pointer-events: none;
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] label:hover {
            z-index: 4;
            color: var(--navy) !important;
            background: #ffffff !important;
            border-color: rgba(148, 177, 170, 0.70) !important;
            transform: translateY(-2px) scale(1.045) !important;
            box-shadow:
                0 8px 18px rgba(23, 51, 71, 0.13),
                inset 0 1px 0 rgba(255,255,255,0.95) !important;
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] label:has(input:checked) {
            color: #ffffff !important;
            border-color: rgba(255, 255, 255, 0.82) !important;
            transform: translateY(-1px) scale(1.01);
            box-shadow:
                inset 0 0 0 1px rgba(255, 255, 255, 0.44),
                0 8px 18px rgba(18, 57, 63, 0.24) !important;
            animation: scale-option-select 260ms cubic-bezier(0.2, 0.8, 0.2, 1);
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] label:has(input:checked)::before {
            opacity: 1;
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] label:has(input:checked):hover {
            transform: translateY(-2px) scale(1.045) !important;
            box-shadow:
                inset 0 0 0 1px rgba(255, 255, 255, 0.52),
                0 11px 22px rgba(18, 57, 63, 0.30) !important;
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] label:hover p,
        [class*="st-key-scale_item_"] [role="radiogroup"] label:hover div,
        [class*="st-key-scale_item_"] [role="radiogroup"] label:has(input:checked) p,
        [class*="st-key-scale_item_"] [role="radiogroup"] label:has(input:checked) div {
            position: relative;
            z-index: 1;
            color: inherit !important;
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] label p {
            width: 100% !important;
            margin: 0 !important;
            text-align: center !important;
        }
        @keyframes assessment-breathe {
            0%, 100% { box-shadow: 0 9px 22px rgba(14, 83, 77, 0.20); }
            50% { box-shadow: 0 12px 30px rgba(14, 83, 77, 0.32); }
        }
        @keyframes assessment-ripple {
            0% { transform: translate(-50%, -50%) scale(0); opacity: 0.52; }
            100% { transform: translate(-50%, -50%) scale(9); opacity: 0; }
        }
        @keyframes assessment-sheen {
            0%, 68% { transform: translateX(-130%); }
            82%, 100% { transform: translateX(130%); }
        }
        @keyframes scale-option-select {
            0% { transform: translateY(0) scale(0.96); }
            58% { transform: translateY(-2px) scale(1.07); }
            100% { transform: translateY(-1px) scale(1); }
        }
        @media (max-width: 760px) {
            .assessment-floating-toolbar {
                position: fixed;
                top: auto;
                right: 0.75rem;
                bottom: 0.75rem;
                left: 0.75rem;
                width: auto;
                flex-direction: row;
                overflow-x: auto;
                justify-content: flex-start;
                border-radius: 8px;
                scrollbar-width: none;
            }
            .assessment-floating-toolbar::-webkit-scrollbar {
                display: none;
            }
            .assessment-tool {
                min-width: 138px;
                padding: 0.55rem 0.65rem;
            }
            .assessment-tool-copy small {
                display: none;
            }
            .st-key-assessment_readiness_panel {
                position: static;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            .assessment-tool,
            .assessment-tool::before,
            [class*="st-key-scale_item_"] [role="radiogroup"] label {
                transition: none !important;
            }
            .assessment-tool.is-active,
            .assessment-tool:hover::after,
            .assessment-tool.is-active::before {
                animation: none !important;
            }
            .assessment-tool:hover {
                transform: none;
            }
            [class*="st-key-scale_item_"] [role="radiogroup"] label:has(input:checked) {
                animation: none !important;
            }
        }
        .panel-kicker {
            margin-bottom: 0.28rem;
        }
        .panel-title {
            color: var(--ink);
            font-family: "Songti SC", "STSong", "Noto Serif CJK SC", "Times New Roman", serif;
            font-size: 1.22rem;
            font-weight: 700;
        }
        .panel-copy {
            margin: 0.2rem 0 0.55rem;
            color: var(--muted);
            font-size: 0.82rem;
            line-height: 1.55;
        }
        .assessment-result-head {
            margin-top: 0.35rem;
            padding-top: 1.05rem;
            border-top: 1px solid var(--line);
        }
        .quality-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem 1.1rem;
            margin: 0.6rem 0 0.2rem;
            color: var(--muted);
            font-size: 0.76rem;
        }
        .quality-strip span::before {
            content: "";
            display: inline-block;
            width: 5px;
            height: 5px;
            margin-right: 0.38rem;
            border-radius: 50%;
            background: #86a99f;
            vertical-align: 0.1em;
        }
        .st-key-assessment_privacy_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-assessment_mode_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-assessment_storage_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-assessment_user_panel [data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid var(--line);
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.68);
            box-shadow: none;
        }
        .st-key-assessment_user_panel .user-card {
            min-height: 58px;
            padding: 0.45rem 0;
            border: 0;
            border-top: 1px solid var(--line);
            border-radius: 0;
            background: transparent;
            box-shadow: none;
        }
        .st-key-assessment_user_panel .user-card:hover {
            border-color: var(--line);
            box-shadow: none;
            transform: none;
        }
        .st-key-interview_chat_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-companion_chat_panel [data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid var(--line);
            border-radius: 8px;
            background: #ffffff;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.72);
        }
        .st-key-app_header .status-pill {
            color: rgba(244, 255, 253, 0.9);
            background: rgba(255, 255, 255, 0.09);
            border-color: rgba(255, 255, 255, 0.14);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
            padding: 0.16rem 0.5rem;
            font-size: 0.76rem;
        }
        .st-key-app_header .status-ok {
            color: #d9fff0;
            background: rgba(44, 202, 149, 0.15);
            border-color: rgba(108, 229, 187, 0.22);
        }
        .st-key-app_header .status-wait {
            color: #fff0c7;
            background: rgba(245, 158, 11, 0.14);
            border-color: rgba(252, 211, 77, 0.22);
        }
        .admin-status-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.32rem;
            margin: 0.35rem 0 0.2rem;
        }
        .admin-status-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.45rem;
            min-width: 0;
            padding: 0.38rem 0.46rem;
            border: 1px solid #dce9e5;
            border-radius: 8px;
            background: #f7faf9;
        }
        .admin-status-key {
            color: #304b50;
            min-width: 0;
            overflow: hidden;
            font-size: 0.78rem;
            font-weight: 620;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .admin-status-value {
            color: #8a5a12;
            background: #fff4d8;
            border: 1px solid #f1d89a;
            border-radius: 999px;
            padding: 0.12rem 0.45rem;
            font-size: 0.72rem;
            font-weight: 680;
            white-space: nowrap;
        }
        .admin-status-value.ok {
            color: #1d6b59;
            background: #e7f6f0;
            border-color: #bde3d7;
        }
        .sidebar-visual {
            margin-top: 1rem;
            overflow: hidden;
            border: 1px solid #d7e7e2;
            border-radius: 14px;
            background: #e8f4ef;
            box-shadow: 0 12px 26px rgba(24, 82, 76, 0.10);
            transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
        }
        .sidebar-visual:hover {
            border-color: #bddfd5;
            box-shadow: 0 16px 34px rgba(24, 82, 76, 0.14);
            transform: translateY(-2px);
        }
        .sidebar-visual img {
            display: block;
            width: 100%;
            height: auto;
            transition: transform 0.35s ease;
        }
        .sidebar-visual:hover img {
            transform: scale(1.012);
        }
        .st-key-app_header div[data-testid="stPopover"] button {
            width: 2rem;
            min-width: 2rem;
            height: 2rem;
            padding: 0;
            border-radius: 7px;
            border: 1px solid rgba(99, 133, 127, 0.20);
            background: rgba(255, 255, 255, 0.58);
            color: var(--accent-strong);
            font-size: 1.18rem;
            line-height: 1;
        }
        .st-key-app_header div[data-testid="stPopover"] button svg {
            display: none;
        }
        .st-key-app_header div[data-testid="stPopover"] button:hover {
            background: rgba(223, 240, 235, 0.90);
            border-color: #bdD8d1;
            color: var(--accent-strong);
        }
        div[data-testid="stPopoverBody"] {
            min-width: 11rem;
            border-radius: 12px;
            padding: 0.65rem;
            box-shadow: 0 16px 34px rgba(18, 52, 56, 0.18);
        }
        div[data-testid="stPopoverBody"] button {
            justify-content: flex-start;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #fbfcfa 0%, #f7f9f6 62%, #f0f4f1 100%);
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebarContent"] {
            padding-top: 0.65rem;
            padding-inline: 0.35rem;
        }
        [data-testid="stSidebar"] [data-testid="stImage"] {
            padding: 0.3rem 0 0.55rem;
        }
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 0.78rem;
            padding: 0.9rem 0.15rem 1rem;
            border-bottom: 1px solid var(--line);
        }
        .sidebar-brand-mark {
            width: 46px;
            height: 46px;
            flex: 0 0 auto;
            padding: 5px;
            border: 1px solid #d2e3dd;
            border-radius: 8px;
            background: #ffffff;
            box-shadow: 0 5px 14px rgba(26, 74, 73, 0.07);
        }
        .sidebar-brand-mark img {
            display: block;
            width: 100%;
            height: 100%;
        }
        .sidebar-brand-kicker {
            color: var(--accent);
            font-size: 0.62rem;
            font-weight: 760;
            letter-spacing: 0.13em;
        }
        .sidebar-brand-name {
            margin-top: 0.12rem;
            color: var(--ink);
            font-family: "Songti SC", "STSong", "Noto Serif CJK SC", "Times New Roman", serif;
            font-size: 1.08rem;
            font-weight: 700;
            line-height: 1.25;
        }
        .sidebar-brand-sub {
            margin-top: 0.12rem;
            color: var(--muted);
            font-size: 0.7rem;
        }
        .sidebar-account {
            padding: 0.82rem 0.15rem 0.78rem;
            border-bottom: 1px solid var(--line);
        }
        .sidebar-account-label {
            color: var(--muted);
            font-size: 0.68rem;
            font-weight: 650;
            letter-spacing: 0.05em;
        }
        .sidebar-account-name {
            margin-top: 0.24rem;
            color: var(--ink);
            font-size: 0.96rem;
            font-weight: 720;
        }
        .sidebar-account-handle {
            margin-left: 0.34rem;
            color: var(--muted);
            font-size: 0.78rem;
            font-weight: 500;
        }
        [data-testid="stSidebar"] .stCaption {
            color: var(--muted);
        }
        div[data-testid="stMetric"] {
            position: relative;
            overflow: hidden;
            background: rgba(255, 255, 255, 0.66);
            border: 1px solid var(--line);
            border-top: 2px solid var(--accent);
            border-radius: 6px;
            padding: 0.7rem 0.85rem;
            min-height: 88px;
            height: 88px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: none;
            transition: box-shadow 0.18s ease, transform 0.18s ease, border-color 0.18s ease;
        }
        div[data-testid="stMetric"]:hover {
            box-shadow: var(--shadow-md);
            border-color: #c8ded9;
            transform: translateY(-2px);
        }
        div[data-testid="stMetricLabel"] {
            color: var(--muted);
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        div[data-testid="stMetricValue"] {
            color: var(--ink);
            font-size: 1.35rem;
            font-weight: 750;
            line-height: 1.2;
            font-variant-numeric: tabular-nums;
            font-feature-settings: "tnum";
        }
        .stButton button {
            min-height: 2.6rem;
            border-radius: 8px;
            border: 1px solid #d3e1df;
            background: #ffffff;
            color: var(--ink);
            font-weight: 600;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
            transition: box-shadow 0.18s ease, transform 0.14s ease, border-color 0.18s ease, background 0.18s ease;
        }
        .stButton button:hover {
            border-color: #9fcac4;
            color: var(--accent-strong);
            box-shadow: 0 8px 18px rgba(15, 118, 110, 0.11);
            transform: translateY(-1px);
        }
        .stButton button:active {
            transform: translateY(0) scale(0.985);
        }
        .stButton button[kind="primary"] {
            background: linear-gradient(135deg, #13857b 0%, #0f6f66 58%, #0a5d57 100%);
            border-color: var(--accent);
            color: #ffffff;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.12),
                0 6px 14px rgba(15, 111, 102, 0.17);
        }
        .stButton button[kind="primary"]:hover {
            background: linear-gradient(135deg, #0f786f 0%, #0b625c 58%, #084d48 100%);
            border-color: var(--accent-strong);
            color: #ffffff;
        }
        .stButton button:focus-visible,
        .stDownloadButton button:focus-visible,
        [data-testid="stTabs"] button[data-baseweb="tab"]:focus-visible,
        .st-key-main_nav [role="radiogroup"] label:focus-within {
            outline: 2px solid rgba(15, 118, 110, 0.35);
            outline-offset: 2px;
        }
        [data-testid="stTabs"] {
            gap: 0.3rem;
        }
        [data-testid="stTabs"] [data-baseweb="tab-list"] {
            display: flex;
            gap: 0.1rem;
            flex-wrap: wrap;
            overflow: visible;
            padding: 0.34rem;
            background: rgba(255, 255, 255, 0.90);
            border: 1px solid var(--line);
            border-radius: 10px;
            box-shadow: var(--shadow-sm);
        }
        [data-testid="stTabs"] button[data-baseweb="tab"] {
            height: 2.45rem;
            min-width: max-content;
            border-radius: 8px;
            padding: 0.35rem 0.55rem;
            color: var(--muted);
            font-size: 0.86rem;
            font-weight: 600;
            border: 1px solid transparent;
            background: transparent;
            transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
        }
        [data-testid="stTabs"] button[data-baseweb="tab"]:hover {
            background: #edf6f4;
            color: var(--accent-strong);
        }
        [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            background: var(--accent-soft);
            color: var(--accent-strong);
            border-color: #d2e3de;
            box-shadow: inset 0 -2px 0 var(--accent);
        }
        [data-testid="stExpander"] {
            background: transparent;
            border: 0;
            border-top: 1px solid var(--line);
            border-radius: 0;
            box-shadow: none;
            overflow: visible;
        }
        [data-testid="stExpander"] summary {
            min-height: 3rem;
            padding: 0.72rem 0;
            color: var(--ink);
            font-family: "Songti SC", "STSong", "Noto Serif CJK SC", "Times New Roman", serif;
            font-size: 1.06rem;
            font-weight: 700;
            background: transparent;
        }
        [data-testid="stExpander"] summary:hover {
            color: var(--accent-strong);
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea {
            border-radius: 8px;
            border-color: var(--line);
            background: #fbfdfc;
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within,
        [data-testid="stNumberInput"] input:focus,
        [data-testid="stTextInput"] input:focus,
        [data-testid="stTextArea"] textarea:focus {
            border-color: var(--accent);
            box-shadow: 0 0 0 1px var(--accent);
        }
        div[data-baseweb="slider"] [role="slider"] {
            background: var(--accent) !important;
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.12);
        }
        div[data-baseweb="radio"] div[role="radio"][aria-checked="true"] > div:first-child {
            background: var(--accent) !important;
            border-color: var(--accent) !important;
        }
        div[data-baseweb="button-group"] button[aria-pressed="true"],
        div[data-baseweb="button-group"] button[aria-selected="true"] {
            background: var(--accent-soft) !important;
            border-color: var(--accent) !important;
            color: var(--accent-strong) !important;
        }
        [class*="st-key-scale_item_"] {
            margin-bottom: 0.55rem;
            padding: 0.68rem 0.72rem 0.72rem;
            border: 1px solid var(--line);
            border-radius: 7px;
            background: rgba(255, 255, 255, 0.64);
        }
        [class*="st-key-scale_item_"] [data-testid="stWidgetLabel"] p {
            color: var(--ink);
            font-size: 0.84rem;
            font-weight: 650;
            line-height: 1.45;
        }
        [class*="st-key-scale_item_"] div[data-baseweb="button-group"] {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(46px, 1fr));
            gap: 0.18rem;
            width: 100%;
            padding: 0.2rem;
            border: 1px solid #dbe4e1;
            border-radius: 7px;
            background: #eef3f1;
        }
        [class*="st-key-scale_item_"] div[data-baseweb="button-group"] button {
            min-width: 0;
            min-height: 2.15rem;
            padding: 0.28rem 0.35rem;
            border: 0 !important;
            border-radius: 5px !important;
            background: transparent;
            color: #607477;
            font-size: 0.72rem;
            font-weight: 650;
            box-shadow: none;
        }
        [class*="st-key-scale_item_"] div[data-baseweb="button-group"] button:hover {
            background: rgba(255, 255, 255, 0.72);
            color: var(--accent-strong);
        }
        [class*="st-key-scale_item_"] div[data-baseweb="button-group"] button[aria-pressed="true"],
        [class*="st-key-scale_item_"] div[data-baseweb="button-group"] button[aria-selected="true"] {
            background: var(--accent) !important;
            color: #ffffff !important;
            box-shadow: 0 2px 7px rgba(15, 111, 102, 0.17);
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] {
            display: flex;
            flex-wrap: nowrap;
            gap: 0.18rem;
            width: 100%;
            padding: 0.2rem;
            border: 1px solid #dbe4e1;
            border-radius: 7px;
            background: #eef3f1;
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] label {
            display: flex;
            flex: 1 1 0;
            align-items: center;
            justify-content: center;
            min-width: 0;
            min-height: 2.2rem;
            margin: 0;
            padding: 0.28rem 0.2rem;
            border-radius: 5px;
            color: #607477;
            font-size: 0.7rem;
            font-weight: 650;
            white-space: nowrap;
            transition: background 0.16s ease, color 0.16s ease, box-shadow 0.16s ease;
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] label:hover {
            background: rgba(255, 255, 255, 0.72);
            color: var(--accent-strong);
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] label:has(input:checked) {
            background: var(--accent);
            color: #ffffff;
            box-shadow: 0 2px 7px rgba(15, 111, 102, 0.17);
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] label:has(input:checked) p,
        [class*="st-key-scale_item_"] [role="radiogroup"] label:has(input:checked) div {
            color: #ffffff !important;
        }
        [class*="st-key-scale_item_"] [role="radiogroup"] label > div:first-child {
            display: none;
        }
        .scale-progress {
            height: 3px;
            margin-top: 0.9rem;
            overflow: hidden;
            border-radius: 999px;
            background: #e3eae7;
        }
        .scale-progress span {
            display: block;
            height: 100%;
            border-radius: inherit;
            background: linear-gradient(90deg, #178477, #7caf9f);
            transition: width 0.2s ease;
        }
        .scale-progress-label {
            margin-top: 0.32rem;
            color: var(--muted);
            font-size: 0.76rem;
            text-align: right;
        }
        .scale-progress-label b {
            color: var(--ink);
            font-variant-numeric: tabular-nums;
        }
        .st-key-conversation_mode_selector [role="radiogroup"] {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.25rem;
            width: 100%;
            padding: 0.25rem;
            border: 1px solid #d9e3df;
            border-radius: 8px;
            background: #eef3f1;
        }
        .st-key-conversation_mode_selector [role="radiogroup"] label {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.3rem;
            min-height: 2.45rem;
            padding: 0.35rem 0.55rem;
            border: 0;
            border-radius: 6px;
            background: transparent;
            cursor: pointer;
            transition: background 0.18s ease, box-shadow 0.18s ease, color 0.18s ease;
        }
        .st-key-conversation_mode_selector [role="radiogroup"] label:hover {
            background: rgba(255, 255, 255, 0.65);
        }
        .st-key-conversation_mode_selector [role="radiogroup"] label:has(input:checked),
        .st-key-conversation_mode_selector [aria-checked="true"] {
            border-color: transparent;
            background: #ffffff;
            box-shadow: 0 2px 7px rgba(24, 70, 73, 0.09);
        }
        .st-key-conversation_mode_selector [role="radiogroup"] label:has(input:checked) *,
        .st-key-conversation_mode_selector [aria-checked="true"] * {
            color: var(--accent-strong) !important;
        }
        .st-key-conversation_mode_selector [role="radiogroup"] label > div:first-child {
            display: none;
        }
        .st-key-main_nav [role="radiogroup"] {
            display: flex;
            flex-wrap: wrap;
            gap: 0.12rem;
            padding: 0 0 0.55rem;
            background:
                linear-gradient(120deg, rgba(255, 255, 255, 0.90), rgba(241, 248, 245, 0.78));
            border: 1px solid rgba(53, 107, 99, 0.13);
            border-radius: 10px;
            padding: 0.28rem 0.34rem;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.82),
                0 8px 22px rgba(24, 70, 73, 0.05);
            backdrop-filter: blur(16px) saturate(1.08);
            -webkit-backdrop-filter: blur(16px) saturate(1.08);
        }
        .st-key-main_nav [role="radiogroup"] label {
            display: inline-flex;
            align-items: center;
            min-height: 2.45rem;
            padding: 0.38rem 0.62rem;
            border: 0;
            border-bottom: 2px solid transparent;
            border-radius: 6px;
            color: var(--muted);
            font-size: 0.86rem;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.18s ease, color 0.18s ease, border-color 0.18s ease, transform 0.14s ease;
        }
        .st-key-main_nav [role="radiogroup"] label:hover {
            background: #edf4f1;
            color: var(--accent-strong);
            border-bottom-color: #b6d2ca;
        }
        .st-key-main_nav [role="radiogroup"] label:has(input:checked),
        .st-key-main_nav [aria-checked="true"] {
            background: linear-gradient(135deg, #e7f3ef 0%, #dbece7 100%);
            border-color: rgba(91, 143, 133, 0.13);
            border-bottom-color: var(--accent);
            box-shadow: 0 3px 8px rgba(31, 91, 85, 0.06);
        }
        .st-key-main_nav [role="radiogroup"] label:has(input:checked) *,
        .st-key-main_nav [aria-checked="true"] * {
            color: var(--accent-strong) !important;
        }
        .st-key-main_nav [role="radiogroup"] label > div:first-child {
            display: none;
        }
        [data-testid="stChatMessage"] {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            margin-bottom: 0.5rem;
            box-shadow: var(--shadow-sm);
            transition: border-color 0.18s ease, box-shadow 0.18s ease;
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            margin-left: 10%;
            border-color: #d1e2dd;
            background: #edf5f2;
        }
        [data-testid="stChatMessage"]:hover {
            border-color: #cfe2dd;
            box-shadow: 0 8px 20px rgba(24, 70, 73, 0.07);
        }
        [data-testid="stChatMessage"] [data-testid="chatAvatarIcon-user"] {
            background: var(--accent);
        }
        [data-testid="stChatMessage"] [data-testid="chatAvatarIcon-assistant"] {
            background: #2f8f83;
        }
        [data-testid="stChatInput"] {
            border-radius: 8px;
            border-color: #d3e1dd;
            background: #ffffff;
            box-shadow: none;
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: var(--accent);
            box-shadow: 0 0 0 3px rgba(15, 111, 102, 0.10);
        }
        [data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 10px;
            overflow: hidden;
            box-shadow: var(--shadow-sm);
        }
        [data-testid="stPlotlyChart"] {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 10px;
            padding: 0.3rem;
            box-shadow: var(--shadow-sm);
        }
        .stDownloadButton button,
        .stFileUploader section {
            border-radius: 8px;
        }
        .stDownloadButton button {
            min-height: 2.6rem;
            border: 1px solid #d3e1df;
            background: #fbfdfc;
            color: var(--accent-strong);
            font-weight: 600;
        }
        .stDownloadButton button:hover {
            border-color: var(--accent);
            background: var(--accent-soft);
            color: var(--accent-strong);
        }
        .risk-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.35rem 0.8rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.9rem;
            border: 1px solid currentColor;
            background: var(--panel);
            box-shadow: 0 4px 12px rgba(24, 52, 59, 0.08);
        }
        .status-pill {
            display: inline-block;
            white-space: nowrap;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid transparent;
        }
        .status-ok {
            color: var(--green);
            background: var(--green-soft);
            border-color: rgba(18, 128, 92, 0.18);
        }
        .status-wait {
            color: var(--amber);
            background: var(--amber-soft);
            border-color: rgba(183, 121, 31, 0.2);
        }
        .status-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            min-height: 28px;
            margin: 0.42rem 0;
            gap: 0.5rem;
            padding: 0.18rem 0;
        }
        .status-label {
            color: var(--muted);
            font-size: 0.84rem;
        }
        .factor-row {
            display: grid;
            grid-template-columns: minmax(0, 1fr) auto;
            grid-template-areas:
                "factor-label factor-value"
                "factor-bar factor-bar"
                "factor-delta factor-delta";
            gap: 0.22rem 0.7rem;
            align-items: center;
            padding: 0.5rem 0;
            border-bottom: 1px solid var(--line);
            min-height: 34px;
        }
        .factor-row:last-child {
            border-bottom: none;
        }
        .factor-label {
            grid-area: factor-label;
            color: var(--muted);
            font-size: 0.86rem;
        }
        .factor-value {
            grid-area: factor-value;
            color: var(--ink);
            font-weight: 650;
            font-size: 0.94rem;
            white-space: nowrap;
        }
        .factor-bar {
            grid-area: factor-bar;
            display: block;
            width: 100%;
            height: 3px;
            overflow: hidden;
            border-radius: 999px;
            background: #e4ebe8;
        }
        .factor-bar i {
            display: block;
            height: 100%;
            border-radius: inherit;
        }
        .factor-delta {
            grid-area: factor-delta;
            color: var(--muted);
            font-size: 0.8rem;
            text-align: left;
            white-space: normal;
            overflow: visible;
        }
        .scale-score-inline {
            display: flex;
            align-items: baseline;
            gap: 0.55rem;
            margin-top: 0.55rem;
            padding-top: 0.75rem;
            border-top: 1px solid var(--line);
            color: var(--muted);
            font-size: 0.82rem;
        }
        .scale-score-inline strong {
            color: var(--ink);
            font-size: 1.2rem;
            font-variant-numeric: tabular-nums;
        }
        .scale-score-inline span:last-child {
            color: var(--accent-strong);
            font-weight: 650;
        }
        .user-card {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 10px;
            padding: 0.8rem;
            margin-bottom: 0.55rem;
            display: flex;
            gap: 0.75rem;
            align-items: center;
            min-height: 96px;
            box-shadow: var(--shadow-sm);
            transition: box-shadow 0.15s ease, transform 0.12s ease, border-color 0.15s ease;
        }
        .user-card:hover {
            box-shadow: var(--shadow-md);
            transform: translateY(-1px);
        }
        .user-card.active {
            border-color: var(--accent);
            box-shadow: 0 0 0 1px rgba(26, 111, 181, 0.22), var(--shadow-sm);
        }
        .user-avatar {
            width: 42px;
            height: 42px;
            border-radius: 50%;
            background: var(--accent);
            color: #ffffff;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 1rem;
            flex: 0 0 auto;
            box-shadow: 0 3px 8px rgba(15, 118, 110, 0.2);
        }
        .user-card-body {
            flex: 1;
            min-width: 0;
        }
        .user-card-name {
            font-weight: 650;
            font-size: 1rem;
            margin-bottom: 0.2rem;
        }
        .tag-pill {
            display: inline-block;
            padding: 0.12rem 0.55rem;
            border-radius: 999px;
            background: var(--accent-soft);
            color: var(--accent);
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.35rem;
            border: 1px solid rgba(15, 118, 110, 0.16);
        }
        .risk-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            margin-right: 0.3rem;
        }
        .logo-lockup svg {
            width: 100%;
            height: auto;
            display: block;
        }
        .logo-lockup {
            margin-bottom: 0.6rem;
        }
        .doc-block {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 10px;
            padding: 1rem 1.2rem;
            line-height: 1.7;
            box-shadow: var(--shadow-sm);
        }
        hr {
            border-color: var(--line);
        }
        .stAlert {
            border-radius: 10px;
            border: 1px solid var(--line);
            box-shadow: var(--shadow-sm);
        }

        /* Research console visual system */
        .block-container {
            padding-top: 1.1rem;
            max-width: 1500px;
        }
        .st-key-app_header {
            padding: 1rem 0 1.05rem;
            margin-bottom: 0.65rem;
            border: 0;
            border-bottom: 1px solid #cbd7d3;
            border-radius: 0;
            background: rgba(255, 255, 255, 0.74);
            box-shadow: none;
            backdrop-filter: blur(12px) saturate(1.02);
            -webkit-backdrop-filter: blur(12px) saturate(1.02);
        }
        .st-key-app_header [data-testid="stHorizontalBlock"] {
            align-items: center;
            gap: 1.2rem;
        }
        .app-header-title {
            gap: 0.95rem;
        }
        .app-mark {
            width: 46px;
            height: 46px;
            padding: 5px;
            border: 0;
            border-radius: 5px;
            background: #112d31;
            box-shadow: none;
        }
        .app-mark:hover {
            background: #173b3f;
            border-color: transparent;
            transform: none;
        }
        .app-kicker {
            margin-bottom: 0.1rem;
            color: var(--navy);
            font-family: "Avenir Next Condensed", "DIN Alternate", sans-serif;
            font-size: 0.66rem;
            font-weight: 800;
            letter-spacing: 0.19em;
            text-transform: uppercase;
        }
        .assessment-hero-main > p {
            max-width: 48rem;
            margin: 0.55rem 0 0;
            color: #657679;
            line-height: 1.7;
        }
        .app-kicker::after {
            width: 2.4rem;
            background: #b7c8cc;
        }
        .app-name {
            font-family: "Songti SC", "STSong", "Noto Serif CJK SC", serif;
            font-size: 1.48rem;
            font-weight: 700;
        }
        .app-sub {
            margin-top: 0.08rem;
            color: #65777b;
            font-size: 0.78rem;
        }
        .header-evidence {
            display: grid;
            grid-template-columns: auto auto;
            align-items: end;
            justify-content: end;
            gap: 0.05rem 0.7rem;
            min-width: 10rem;
            padding-left: 1.2rem;
            border-left: 1px solid #d3deda;
        }
        .header-evidence-label {
            grid-column: 1 / -1;
            color: #76878a;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.61rem;
            font-weight: 700;
            letter-spacing: 0.13em;
            text-align: right;
            text-transform: uppercase;
        }
        .header-evidence strong {
            color: var(--navy);
            font-family: "Avenir Next Condensed", "DIN Alternate", sans-serif;
            font-size: 1.6rem;
            font-weight: 750;
            line-height: 1;
            font-variant-numeric: tabular-nums;
        }
        .header-evidence span:last-child {
            color: #617377;
            font-size: 0.76rem;
            line-height: 1.35;
        }
        .st-key-app_header div[data-testid="stPopover"] button {
            width: auto;
            min-width: 4.55rem;
            height: 2.35rem;
            padding: 0 0.72rem;
            border: 1px solid #bdcbc8;
            border-radius: 4px;
            background: transparent;
            color: var(--navy);
            font-family: "Avenir Next", "PingFang SC", sans-serif;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }
        .st-key-app_header div[data-testid="stPopover"] button:hover {
            border-color: var(--navy);
            background: var(--navy);
            color: #ffffff;
        }
        div[data-testid="stPopoverBody"] {
            min-width: 15rem;
            padding: 0.8rem;
            border: 1px solid #cbd8d4;
            border-radius: 4px;
            background: #ffffff;
            box-shadow: 0 16px 40px rgba(20, 47, 52, 0.14);
        }
        .st-key-main_nav {
            width: 100% !important;
            max-width: 100%;
            margin: 0.1rem 0 1.15rem;
        }
        .st-key-main_nav > div,
        .st-key-main_nav [data-testid="stRadio"] {
            width: 100% !important;
            max-width: 100%;
        }
        .st-key-main_nav [role="radiogroup"] {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(8.3rem, 1fr));
            gap: 1px;
            width: 100%;
            padding: 1px;
            overflow: hidden;
            border: 1px solid #cad7d3;
            border-radius: 5px;
            background: #cad7d3;
            box-shadow: none;
            backdrop-filter: none;
            -webkit-backdrop-filter: none;
        }
        .st-key-main_nav [role="radiogroup"] label {
            display: flex;
            align-items: center;
            min-height: 3.25rem;
            padding: 0.52rem 0.66rem;
            border: 0;
            border-radius: 0;
            background: rgba(255, 255, 255, 0.94);
            color: #53666b;
            font-family: "Avenir Next Condensed", "DIN Alternate", "PingFang SC", sans-serif;
            font-size: 0.78rem;
            font-weight: 700;
            line-height: 1.24;
            letter-spacing: 0.015em;
            white-space: pre-line;
            word-break: keep-all;
            overflow-wrap: normal;
        }
        .st-key-main_nav [role="radiogroup"] label p {
            margin: 0;
            color: inherit;
            font-family: inherit;
            font-size: 0.76rem !important;
            font-weight: 700;
            line-height: 1.24 !important;
            white-space: pre-line;
            word-break: keep-all;
            overflow-wrap: normal;
        }
        .st-key-main_nav [role="radiogroup"] label:hover {
            background: #f0f5f3;
            color: var(--navy);
            border-bottom-color: transparent;
        }
        .st-key-main_nav [role="radiogroup"] label:has(input:checked),
        .st-key-main_nav [aria-checked="true"] {
            background: var(--navy);
            border: 0;
            border-bottom-color: transparent;
            box-shadow: none;
        }
        .st-key-main_nav [role="radiogroup"] label:has(input:checked) *,
        .st-key-main_nav [aria-checked="true"] * {
            color: #ffffff !important;
        }
        .st-key-main_nav [role="radiogroup"] label > div:first-child {
            display: none;
        }
        div[data-testid="stMetric"] {
            min-height: 94px;
            height: 94px;
            padding: 0.75rem 0.9rem;
            border: 1px solid var(--line);
            border-left: 3px solid var(--accent);
            border-top: 1px solid var(--line);
            border-radius: 3px;
            background: #ffffff;
            box-shadow: none;
        }
        div[data-testid="stMetric"]:hover {
            border-color: #bacbc6;
            border-left-color: var(--navy);
            box-shadow: 0 10px 28px rgba(20, 47, 52, 0.07);
            transform: translateY(-1px);
        }
        div[data-testid="stMetricLabel"] {
            color: #6a7a7d;
            font-family: "Avenir Next Condensed", "DIN Alternate", "PingFang SC", sans-serif;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
        }
        div[data-testid="stMetricValue"] {
            color: var(--navy);
            font-family: "Avenir Next", "PingFang SC", sans-serif;
            font-size: 1.42rem;
        }
        .stButton button,
        .stDownloadButton button,
        .stFormSubmitButton button {
            min-height: 2.6rem;
            border: 1px solid #c7d3d0;
            border-radius: 4px;
            background: #ffffff;
            color: var(--navy);
            box-shadow: none;
            font-weight: 700;
        }
        .stButton button:hover,
        .stDownloadButton button:hover {
            border-color: var(--navy);
            background: #f3f6f5;
            color: var(--navy);
            box-shadow: none;
            transform: translateY(-1px);
        }
        .stButton button[kind="primary"],
        .stFormSubmitButton button[kind="primary"],
        .stButton button[data-testid="stBaseButton-primary"],
        .stFormSubmitButton button[data-testid="stBaseButton-primary"],
        div[data-testid="stFormSubmitButton"] button {
            border-color: var(--navy);
            border-radius: 4px;
            background: var(--navy);
            color: #ffffff;
            box-shadow: none;
        }
        .stButton button[kind="primary"]:hover,
        .stFormSubmitButton button[kind="primary"]:hover,
        .stButton button[data-testid="stBaseButton-primary"]:hover,
        .stFormSubmitButton button[data-testid="stBaseButton-primary"]:hover,
        div[data-testid="stFormSubmitButton"] button:hover {
            border-color: #0f2635;
            background: #0f2635;
            color: #ffffff;
            filter: none;
            transform: translateY(-1px);
        }
        .stButton button[data-testid="stBaseButton-primary"] p,
        .stFormSubmitButton button[data-testid="stBaseButton-primary"] p,
        div[data-testid="stFormSubmitButton"] button p {
            color: #ffffff !important;
        }
        .stButton button:focus-visible,
        .stDownloadButton button:focus-visible,
        .stFormSubmitButton button:focus-visible,
        [data-testid="stTabs"] button[data-baseweb="tab"]:focus-visible,
        .st-key-main_nav [role="radiogroup"] label:focus-within {
            outline: 2px solid rgba(23, 51, 71, 0.42);
            outline-offset: 2px;
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea {
            border-radius: 4px;
            border-color: #cbd7d3;
            background: #fbfcfb;
            box-shadow: none;
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within,
        [data-testid="stNumberInput"] input:focus,
        [data-testid="stTextInput"] input:focus,
        [data-testid="stTextArea"] textarea:focus {
            border-color: var(--navy);
            box-shadow: 0 0 0 2px rgba(23, 51, 71, 0.10);
        }
        [data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 1.15rem;
            padding: 0;
            border: 0;
            border-bottom: 1px solid #cfdad6;
            border-radius: 0;
            background: transparent;
            box-shadow: none;
        }
        [data-testid="stTabs"] button[data-baseweb="tab"] {
            height: 2.7rem;
            padding: 0.3rem 0.1rem;
            border: 0;
            border-bottom: 2px solid transparent;
            border-radius: 0;
            background: transparent;
            color: #657679;
            font-weight: 700;
        }
        [data-testid="stTabs"] button[data-baseweb="tab"]:hover {
            background: transparent;
            color: var(--navy);
        }
        [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            background: transparent;
            color: var(--navy);
            border-bottom-color: var(--navy);
            box-shadow: none;
        }
        [data-testid="stExpander"] {
            border-top: 1px solid #d4dfdb;
            background: rgba(255, 255, 255, 0.42);
        }
        [data-testid="stExpander"] summary {
            font-family: "Avenir Next", "PingFang SC", sans-serif;
            font-size: 0.96rem;
        }
        [class*="st-key-scale_item_"] {
            border-radius: 3px;
            background: #ffffff;
        }
        [class*="st-key-scale_item_"] div[data-baseweb="button-group"],
        [class*="st-key-scale_item_"] [role="radiogroup"],
        .st-key-conversation_mode_selector [role="radiogroup"] {
            border-radius: 3px;
            background: #eef2f0;
        }
        [class*="st-key-scale_item_"] div[data-baseweb="button-group"] button,
        [class*="st-key-scale_item_"] [role="radiogroup"] label,
        .st-key-conversation_mode_selector [role="radiogroup"] label {
            border-radius: 2px;
        }
        [class*="st-key-scale_item_"] div[data-baseweb="button-group"] button[aria-pressed="true"],
        [class*="st-key-scale_item_"] div[data-baseweb="button-group"] button[aria-selected="true"],
        [class*="st-key-scale_item_"] [role="radiogroup"] label:has(input:checked),
        .st-key-conversation_mode_selector [role="radiogroup"] label:has(input:checked),
        .st-key-conversation_mode_selector [aria-checked="true"] {
            background: var(--navy) !important;
            color: #ffffff !important;
            box-shadow: none;
        }
        .st-key-conversation_mode_selector [role="radiogroup"] label:has(input:checked) *,
        .st-key-conversation_mode_selector [aria-checked="true"] * {
            color: #ffffff !important;
        }
        [data-testid="stChatMessage"] {
            border: 0;
            border-left: 3px solid #bdd0cb;
            border-radius: 0;
            background: #ffffff;
            box-shadow: none;
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            border-left-color: var(--navy);
            background: #e9eff1;
        }
        [data-testid="stChatMessage"]:hover {
            border-color: #b7cac5;
            border-left-color: var(--navy);
            box-shadow: none;
        }
        [data-testid="stChatInput"] {
            border-radius: 4px;
            border-color: #c6d3cf;
            background: #ffffff;
        }
        [data-testid="stDataFrame"],
        [data-testid="stPlotlyChart"] {
            border-radius: 3px;
            border-color: #d1dcd8;
            box-shadow: none;
        }
        [data-testid="stPlotlyChart"] svg text {
            font-family: "Avenir Next", "PingFang SC", sans-serif !important;
            fill: #53666a !important;
        }
        .user-card {
            min-height: 92px;
            border: 0;
            border-left: 3px solid #b9cbc6;
            border-radius: 0;
            background: #ffffff;
            box-shadow: none;
        }
        .user-card:hover {
            border-left-color: var(--navy);
            box-shadow: 0 9px 22px rgba(20, 47, 52, 0.07);
            transform: translateX(2px);
        }
        .user-card.active {
            border-left-color: var(--accent);
            box-shadow: none;
        }
        .user-avatar {
            border-radius: 4px;
            background: var(--navy);
            box-shadow: none;
        }
        .tag-pill,
        .status-pill,
        .risk-badge {
            border-radius: 3px;
        }
        .assessment-hero {
            padding: 1.35rem 0 1rem;
            margin-bottom: 0.75rem;
        }
        .assessment-hero-grid {
            display: grid;
            grid-template-columns: minmax(0, 1.45fr) minmax(260px, 0.55fr);
            gap: 2rem;
            align-items: stretch;
        }
        .assessment-eyebrow,
        .panel-kicker {
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.65rem;
            font-weight: 700;
            letter-spacing: 0.13em;
            text-transform: uppercase;
        }
        .assessment-title-row {
            margin-top: 0.42rem;
        }
        .assessment-title-row h2 {
            font-size: clamp(2.35rem, 3.2vw, 3.35rem);
        }
        .assessment-local-badge {
            border-radius: 3px;
            background: #ffffff;
            color: #53666a;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.66rem;
            letter-spacing: 0.05em;
        }
        .assessment-evidence-panel {
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            padding: 0.2rem 0 0.2rem 1.15rem;
            border-left: 2px solid var(--navy);
        }
        .evidence-panel-label {
            color: #718285;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.62rem;
            font-weight: 700;
            letter-spacing: 0.13em;
            text-transform: uppercase;
        }
        .evidence-panel-row {
            display: grid;
            grid-template-columns: 1.9rem minmax(0, 1fr) auto;
            gap: 0.7rem;
            align-items: center;
            padding: 0.58rem 0;
            border-bottom: 1px solid #d5dfdc;
        }
        .evidence-panel-row:last-child {
            border-bottom: 0;
        }
        .evidence-panel-row b {
            color: #8c9a9c;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.66rem;
        }
        .evidence-panel-row span {
            color: var(--ink);
            font-size: 0.83rem;
            font-weight: 700;
        }
        .evidence-panel-row small {
            color: var(--accent);
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.6rem;
            font-weight: 700;
            letter-spacing: 0.06em;
        }
        .assessment-steps {
            margin-top: 1.2rem;
            border-color: #cfdad6;
        }
        .assessment-steps span {
            color: #657579;
            font-family: "Avenir Next Condensed", "DIN Alternate", "PingFang SC", sans-serif;
            font-size: 0.74rem;
            letter-spacing: 0.02em;
        }
        .assessment-steps b {
            color: var(--clay);
            font-family: "SFMono-Regular", "Menlo", monospace;
        }
        .panel-title {
            font-size: 1.12rem;
        }
        .panel-copy {
            color: #68797c;
        }
        .st-key-assessment_privacy_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-assessment_mode_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-assessment_storage_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-assessment_user_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-interview_chat_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-companion_chat_panel [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 3px;
            border-color: #d1dcd8;
            background: #ffffff;
            box-shadow: none;
        }
        [data-testid="stSidebar"] {
            min-width: 285px;
            background: #102a2e;
            border-right: 0;
        }
        [data-testid="stSidebarContent"] {
            padding: 0.9rem 0.8rem 1.2rem;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] .stCaption {
            color: #dce8e5;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #9db2b1;
        }
        [data-testid="stSidebar"] hr {
            border-color: rgba(221, 235, 231, 0.16);
        }
        .sidebar-brand {
            padding: 0.4rem 0.15rem 1rem;
            border-bottom: 1px solid rgba(220, 233, 229, 0.15);
        }
        .sidebar-brand-mark {
            border: 1px solid rgba(232, 241, 238, 0.20);
            border-radius: 4px;
            background: #f0f5f2;
        }
        .sidebar-brand-kicker {
            color: #91b8b0;
            font-family: "SFMono-Regular", "Menlo", monospace;
            letter-spacing: 0.12em;
        }
        .sidebar-brand-name {
            color: #ffffff;
            font-size: 1.02rem;
        }
        .sidebar-brand-sub {
            color: #9db2b1;
        }
        .sidebar-account {
            border-bottom-color: rgba(220, 233, 229, 0.15);
        }
        .sidebar-account-label,
        .sidebar-account-handle {
            color: #9db2b1;
        }
        .sidebar-account-name {
            color: #ffffff;
        }
        [data-testid="stSidebar"] .stButton button {
            border-color: rgba(221, 235, 231, 0.25);
            background: transparent;
            color: #edf4f2;
        }
        [data-testid="stSidebar"] .stButton button:hover {
            border-color: #8db4ab;
            background: rgba(255, 255, 255, 0.07);
            color: #ffffff;
        }
        [data-testid="stSidebar"] [data-baseweb="input"] {
            border-color: rgba(221, 235, 231, 0.20);
            border-radius: 4px;
            background: rgba(255, 255, 255, 0.06);
        }
        [data-testid="stSidebar"] input {
            color: #ffffff;
        }
        [data-testid="stSidebar"] div[data-baseweb="toggle"] {
            filter: saturate(0.72);
        }
        .sidebar-protocol {
            margin-top: 1rem;
            padding-top: 0.95rem;
            border-top: 1px solid rgba(221, 235, 231, 0.15);
        }
        .sidebar-protocol-title {
            color: #89aaa4;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.61rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .sidebar-protocol-row {
            display: grid;
            grid-template-columns: 1.55rem minmax(0, 1fr);
            gap: 0.55rem;
            padding: 0.55rem 0;
            border-bottom: 1px solid rgba(221, 235, 231, 0.10);
        }
        .sidebar-protocol-row:last-child {
            border-bottom: 0;
        }
        .sidebar-protocol-row b {
            color: #d1a060;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.63rem;
        }
        .sidebar-protocol-row span {
            color: #dce8e5;
            font-size: 0.76rem;
            line-height: 1.35;
        }
        .doc-block {
            border-radius: 3px;
            box-shadow: none;
        }
        .stAlert {
            border-radius: 3px;
            box-shadow: none;
        }

        /* Layout refinement: quieter chrome, clearer scanning hierarchy */
        :root {
            --canvas: #f2f5f3;
            --panel: #ffffff;
            --line: #cfdcd7;
            --line-strong: #b9cac4;
            --muted: #5f7174;
            --ink: #152a2d;
        }
        .stApp {
            background: var(--canvas);
        }
        .block-container {
            max-width: 1480px;
            padding-top: 0.9rem;
            padding-bottom: 3.2rem;
        }
        h3 {
            margin: 0.1rem 0 0.42rem;
            font-size: 1.58rem;
            line-height: 1.25;
        }
        h4 {
            margin: 1.25rem 0 0.55rem;
            position: relative;
            padding-left: 0.62rem;
            font-size: 1.04rem;
            line-height: 1.35;
        }
        h4::before {
            content: "";
            position: absolute;
            left: 0;
            top: 0.2em;
            bottom: 0.16em;
            width: 2px;
            border-radius: 2px;
            background: #b47b3f;
        }
        [data-testid="stCaptionContainer"] p {
            color: #5b6d70;
            font-size: 0.82rem;
        }
        .page-intro {
            display: grid;
            grid-template-columns: minmax(0, 1fr);
            gap: 0.35rem;
            margin: 0.05rem 0 1rem;
            padding: 0.15rem 0 0.9rem;
            border-bottom: 1px solid var(--line);
        }
        .page-intro-eyebrow {
            color: #355e5a;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.61rem;
            font-weight: 750;
            letter-spacing: 0.13em;
            text-transform: uppercase;
        }
        .page-intro h2 {
            margin: 0.14rem 0 0;
            color: var(--ink);
            font-family: "Songti SC", "STSong", "Noto Serif CJK SC", serif;
            font-size: clamp(1.72rem, 2vw, 2.05rem);
            font-weight: 700;
            line-height: 1.2;
        }
        .page-intro p {
            max-width: 66rem;
            margin: 0.28rem 0 0;
            color: #5c6f72;
            font-size: 0.84rem;
            line-height: 1.62;
        }
        .st-key-app_header {
            padding: 0.75rem 0.85rem 0.78rem;
            margin-bottom: 0.55rem;
            border: 1px solid #d6e0dc;
            border-radius: 4px;
            background: rgba(255, 255, 255, 0.92);
            box-shadow: 0 8px 24px rgba(20, 47, 52, 0.04);
        }
        .st-key-app_header [data-testid="stHorizontalBlock"] {
            gap: 0.9rem;
        }
        .app-mark {
            width: 42px;
            height: 42px;
        }
        .app-name {
            font-size: 1.34rem;
            line-height: 1.2;
        }
        .header-evidence {
            min-width: 8.8rem;
            padding-left: 0.95rem;
        }
        .header-evidence strong {
            font-size: 1.42rem;
        }
        .st-key-app_header div[data-testid="stPopover"] button {
            min-width: 5.2rem;
            height: 2.25rem;
        }

        /* The 13 admin destinations form a centered 7 + 6 matrix. */
        .st-key-main_nav {
            margin: 0.05rem 0 0.95rem;
        }
        .st-key-main_nav [role="radiogroup"]:has(label:nth-child(13)) {
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: 1px;
            padding: 1px;
            overflow: hidden;
            border: 1px solid var(--line-strong);
            border-radius: 4px;
            background: var(--line-strong);
        }
        .st-key-main_nav
            [role="radiogroup"]:has(label:nth-child(13))
            label {
            flex: 0 0 calc(14.2857% - 2px);
            max-width: calc(14.2857% - 2px);
            margin: 0 !important;
        }
        .st-key-main_nav [role="radiogroup"] label {
            min-height: 2.9rem;
            padding: 0.38rem 0.52rem;
            background: #ffffff;
            font-size: 0.73rem;
        }
        .st-key-main_nav [role="radiogroup"] label p {
            font-size: 0.7rem !important;
            line-height: 1.28 !important;
        }
        .st-key-main_nav [role="radiogroup"] label:hover {
            background: #f3f7f5;
        }
        .st-key-main_nav [role="radiogroup"] label:has(input:checked),
        .st-key-main_nav [aria-checked="true"] {
            background: #173347;
            box-shadow: inset 0 -3px 0 #c79a58;
        }

        .assessment-hero {
            padding: 0.85rem 0 0.72rem;
            margin-bottom: 0.65rem;
        }
        .assessment-title-row h2 {
            font-size: clamp(2.1rem, 2.75vw, 2.85rem);
        }
        .assessment-hero-main > p {
            max-width: 50rem;
            margin-top: 0.4rem;
            font-size: 0.86rem;
            line-height: 1.62;
        }
        .assessment-steps {
            margin-top: 0.8rem;
        }
        .assessment-steps span {
            padding-top: 0.48rem;
            padding-bottom: 0.48rem;
        }
        .assessment-eyebrow,
        .panel-kicker {
            color: #365f5b;
        }
        .panel-title {
            margin-top: 0.08rem;
            font-size: 1.1rem;
        }
        .panel-copy {
            max-width: 42rem;
            color: #5d7073;
            font-size: 0.8rem;
        }
        .st-key-assessment_privacy_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-assessment_mode_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-assessment_storage_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-assessment_user_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-interview_chat_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-companion_chat_panel [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: #cbd9d4;
            background: #fbfcfb;
        }
        .st-key-interview_chat_panel [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-companion_chat_panel [data-testid="stVerticalBlockBorderWrapper"] {
            padding: 0.9rem 1rem 0.75rem;
            border: 0;
            border-radius: 0;
            background: transparent;
            box-shadow: none;
        }
        div[data-testid="stMetric"] {
            min-height: 86px;
            height: auto;
            padding: 0.68rem 0.82rem;
            border-left-width: 2px;
            border-radius: 4px;
            background: #ffffff;
        }
        div[data-testid="stMetricLabel"] {
            color: #5b6d70;
            letter-spacing: 0.035em;
        }
        div[data-testid="stMetricValue"] {
            margin-top: 0.18rem;
            font-size: 1.42rem;
            font-weight: 720;
            line-height: 1.15;
        }
        .user-card {
            min-height: 74px;
            margin-bottom: 0.4rem;
            padding: 0.68rem 0.76rem;
            border: 1px solid #d5e0dc;
            border-left: 2px solid #9fb7b0;
            border-radius: 3px;
        }
        .user-card.active {
            border-left-color: var(--accent);
            box-shadow: inset 3px 0 0 rgba(12, 107, 98, 0.08);
        }
        .user-avatar {
            width: 38px;
            height: 38px;
            border-radius: 3px;
        }
        .record-detail-kicker {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            margin: 0 0 0.48rem;
            color: #6b7d80;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.62rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
        }
        .record-detail-kicker::after {
            content: "";
            flex: 1;
            height: 1px;
            background: #d5dfdc;
        }
        .record-detail-head {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            min-height: 70px;
            margin: 0 0 0.58rem;
            padding: 0.65rem 0.8rem;
            border: 1px solid #d3dfda;
            border-left: 2px solid var(--navy);
            border-radius: 3px;
            background: #ffffff;
        }
        .record-detail-head .user-avatar {
            width: 42px;
            height: 42px;
        }
        .record-detail-name {
            margin-bottom: 0.22rem;
            color: var(--ink);
            font-family: "Songti SC", "STSong", serif;
            font-size: 1.24rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .record-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.3rem;
        }
        .tag-pill,
        .risk-badge {
            border-radius: 2px;
        }
        .inline-action-note {
            color: #5f7174;
            font-size: 0.8rem;
            line-height: 1.55;
        }
        [data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 1.4rem;
            margin-bottom: 0.2rem;
        }
        [data-testid="stTabs"] button[data-baseweb="tab"] {
            font-size: 0.88rem;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #d2ded9;
            border-radius: 3px;
            overflow: hidden;
        }
        [data-testid="stPlotlyChart"] {
            padding: 0.4rem 0.35rem 0.15rem;
            border: 1px solid #d3ddd8;
            border-radius: 5px;
            background: #ffffff;
            box-shadow: 0 7px 20px rgba(18, 49, 47, 0.035);
        }
        [data-testid="stJson"] {
            padding: 0.75rem;
            border: 1px solid #d4dfda;
            border-radius: 5px;
            background: #f8faf8;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child,
        [data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child {
            font-size: 0;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child::before {
            content: "拖拽数据文件到此处";
            color: #273d40;
            font-size: 0.88rem;
            font-weight: 650;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child::before {
            content: "单个文件不超过 200 MB · CSV";
            color: #647679;
            font-size: 0.75rem;
            font-weight: 500;
        }
        [data-testid="stFileUploaderDropzone"] button {
            font-size: 0;
        }
        [data-testid="stFileUploaderDropzone"] button::after {
            content: "选择文件";
            font-size: 0.82rem;
        }
        [data-testid="stExpander"] {
            margin-bottom: 0.45rem;
            border: 1px solid #d5dfdc;
            border-radius: 3px;
            background: rgba(255, 255, 255, 0.62);
        }
        [data-testid="stExpander"] summary {
            padding-top: 0.18rem;
            padding-bottom: 0.18rem;
        }
        .stButton button,
        .stDownloadButton button,
        .stFormSubmitButton button {
            min-height: 2.45rem;
            padding-inline: 0.9rem;
        }
        .stButton button[kind="primary"],
        .stFormSubmitButton button[kind="primary"],
        .stButton button[data-testid="stBaseButton-primary"],
        .stFormSubmitButton button[data-testid="stBaseButton-primary"] {
            box-shadow: inset 0 -2px 0 rgba(255, 255, 255, 0.08);
        }

        /* Editorial clinical workspace: navigation in the rail, task-first canvas */
        :root {
            --canvas: #eef1ed;
            --panel: #ffffff;
            --ink: #142725;
            --muted: #60716f;
            --line: #d3ddd8;
            --line-strong: #becdc7;
            --navy: #10313b;
            --accent: #1f7468;
            --accent-strong: #155d54;
            --bronze: #b47b3f;
            --paper: #fbfcfa;
        }
        .stApp {
            background: var(--canvas);
            color: var(--ink);
        }
        .block-container {
            max-width: 1460px;
            padding: 0.9rem 1.25rem 3rem;
        }
        .st-key-app_header {
            position: sticky;
            top: 0.35rem;
            z-index: 80;
            padding: 0.62rem 0 0.72rem;
            margin-bottom: 0.55rem;
            border: 0;
            border-bottom: 1px solid #c7d3ce;
            border-radius: 0;
            background: rgba(238, 241, 237, 0.91);
            box-shadow: none;
            backdrop-filter: blur(14px) saturate(1.08);
            -webkit-backdrop-filter: blur(14px) saturate(1.08);
        }
        .app-header-title {
            gap: 0.75rem;
        }
        .app-mark {
            width: 38px;
            height: 38px;
            padding: 4px;
            border-radius: 4px;
            background: #102f33;
        }
        .app-kicker {
            color: #65817b;
            font-size: 0.58rem;
            letter-spacing: 0.15em;
        }
        .app-kicker::after {
            width: 1.6rem;
        }
        .app-name {
            font-size: 1.18rem;
        }
        .app-sub {
            margin-top: 0;
            color: #6a7a77;
            font-size: 0.71rem;
        }
        .header-context {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 1.6rem;
            text-align: right;
        }
        .header-context-label {
            color: #7b8c87;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.55rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .header-context-page {
            margin-top: 0.08rem;
            color: var(--ink);
            font-family: "Songti SC", "STSong", serif;
            font-size: 0.96rem;
            font-weight: 700;
        }
        .header-ready {
            display: grid;
            gap: 0.16rem;
            min-width: 7.8rem;
        }
        .header-ready span {
            color: #356c60;
            font-size: 0.72rem;
            font-weight: 720;
        }
        .header-ready i,
        .sidebar-ready i {
            display: inline-block;
            width: 6px;
            height: 6px;
            margin-right: 0.38rem;
            border-radius: 50%;
            background: #4ec098;
            box-shadow: 0 0 0 3px rgba(78, 192, 152, 0.12);
            vertical-align: 0.08em;
            animation: status-dot-in 520ms cubic-bezier(0.2, 0.8, 0.2, 1) 180ms both;
        }
        .header-ready small {
            color: #7b8b87;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.57rem;
            letter-spacing: 0.05em;
        }
        .st-key-app_header div[data-testid="stPopover"] button {
            min-width: 5.15rem;
            height: 2.12rem;
            border-color: #bac8c3;
            background: rgba(255, 255, 255, 0.42);
        }
        .stButton button,
        .stDownloadButton button,
        .stFormSubmitButton button,
        .st-key-app_header div[data-testid="stPopover"] button,
        [data-testid="stTabs"] button[data-baseweb="tab"],
        [data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button {
            transition:
                background-color 160ms cubic-bezier(0.2, 0.8, 0.2, 1),
                border-color 160ms cubic-bezier(0.2, 0.8, 0.2, 1),
                color 160ms cubic-bezier(0.2, 0.8, 0.2, 1),
                box-shadow 160ms cubic-bezier(0.2, 0.8, 0.2, 1),
                transform 160ms cubic-bezier(0.2, 0.8, 0.2, 1);
        }
        .stButton button:active,
        .stDownloadButton button:active,
        .stFormSubmitButton button:active {
            transform: translateY(0) scale(0.975);
            box-shadow: inset 0 2px 5px rgba(18, 49, 47, 0.12);
        }
        .stButton button:focus-visible,
        .stDownloadButton button:focus-visible,
        .stFormSubmitButton button:focus-visible,
        [data-testid="stPopoverButton"]:focus-visible,
        [data-testid="stTabs"] button[data-baseweb="tab"]:focus-visible {
            outline: 2px solid rgba(180, 123, 63, 0.55);
            outline-offset: 2px;
        }

        [data-testid="stSidebar"][aria-expanded="true"] {
            min-width: 264px;
            background: #0b2725;
        }
        [data-testid="stSidebar"][aria-expanded="true"]
            button[data-testid="stBaseButton-headerNoPadding"] {
            display: inline-flex !important;
            align-items: center;
            justify-content: center;
            gap: 0.22rem;
            width: auto !important;
            min-width: 4.25rem !important;
            height: 2.05rem !important;
            padding: 0 0.5rem !important;
            border: 1px solid rgba(210, 160, 94, 0.72) !important;
            border-radius: 4px !important;
            background: rgba(210, 160, 94, 0.13) !important;
            color: #f0d3a8 !important;
            box-shadow: none !important;
            transition:
                background-color 160ms ease,
                border-color 160ms ease,
                color 160ms ease,
                transform 160ms ease !important;
        }
        [data-testid="stSidebar"][aria-expanded="true"]
            button[data-testid="stBaseButton-headerNoPadding"]::after {
            content: "收起";
            color: inherit;
            font-family: "Avenir Next", "PingFang SC", sans-serif;
            font-size: 0.65rem;
            font-weight: 720;
            line-height: 1;
        }
        [data-testid="stSidebar"][aria-expanded="true"]
            button[data-testid="stBaseButton-headerNoPadding"]:hover {
            border-color: #d2a05e !important;
            background: #d2a05e !important;
            color: #102a28 !important;
            transform: translateY(-1px);
        }
        [data-testid="stSidebar"][aria-expanded="true"]
            button[data-testid="stBaseButton-headerNoPadding"] svg {
            width: 1rem !important;
            height: 1rem !important;
        }
        [data-testid="stSidebar"][aria-expanded="false"] {
            width: 0 !important;
            min-width: 0 !important;
            max-width: 0 !important;
            flex-basis: 0 !important;
            margin: 0 !important;
            border: 0 !important;
            background: transparent !important;
            overflow: hidden !important;
        }
        [data-testid="stSidebar"][aria-expanded="false"]
            [data-testid="stSidebarContent"] {
            visibility: hidden;
        }
        .dsh-sidebar-restore {
            position: fixed !important;
            top: 112px !important;
            left: 0 !important;
            z-index: 99990 !important;
            display: none;
            align-items: center;
            justify-content: center;
            gap: 0.24rem;
            width: 72px !important;
            height: 36px !important;
            padding: 0 0.48rem !important;
            border: 1px solid #c28c4f;
            border-left: 0;
            border-radius: 0 6px 6px 0;
            background: #0b2725 !important;
            color: #ffffff !important;
            box-shadow:
                inset 3px 0 0 #d2a05e,
                8px 9px 20px rgba(18, 49, 47, 0.22);
            cursor: pointer;
            font-family: "Avenir Next", sans-serif;
            font-size: 0.66rem;
            font-weight: 720;
            line-height: 1.1;
            white-space: nowrap;
            transition:
                width 160ms cubic-bezier(0.2, 0.8, 0.2, 1),
                background-color 160ms ease,
                box-shadow 160ms ease;
        }
        .dsh-sidebar-restore:hover {
            width: 82px !important;
            background: #163f3a !important;
            box-shadow:
                inset 3px 0 0 #e2b778,
                10px 12px 24px rgba(18, 49, 47, 0.28);
        }
        .dsh-sidebar-restore:focus-visible {
            outline: 2px solid #d2a05e;
            outline-offset: 3px;
        }
        [data-testid="stExpandSidebarButton"] {
            display: none !important;
        }
        [data-testid="stSidebarContent"] {
            padding: 0.85rem 0.8rem 1rem;
        }
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.25rem 0.1rem 0.9rem;
            border-bottom-color: rgba(225, 239, 234, 0.12);
        }
        .sidebar-brand-mark {
            width: 42px;
            height: 42px;
            padding: 5px;
            flex: 0 0 auto;
            border: 0;
            border-radius: 5px;
            background: #f2f7f4;
        }
        .sidebar-brand-mark img {
            display: block;
            width: 100%;
            height: 100%;
        }
        .sidebar-brand-kicker {
            color: #88aaa2;
            font-size: 0.55rem;
            letter-spacing: 0.13em;
        }
        .sidebar-brand-name {
            margin-top: 0.08rem;
            font-family: "Songti SC", "STSong", serif;
            font-size: 0.98rem;
            letter-spacing: 0.01em;
        }
        .sidebar-brand-sub {
            margin-top: 0.04rem;
            color: #819d97;
            font-size: 0.66rem;
        }
        .sidebar-account {
            margin: 0.7rem 0 0.45rem;
            padding: 0.58rem 0.6rem;
            border: 1px solid rgba(222, 237, 232, 0.10);
            border-radius: 4px;
            background: rgba(255, 255, 255, 0.025);
        }
        .sidebar-account-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.4rem;
        }
        .sidebar-account-label {
            margin: 0;
            font-size: 0.62rem;
        }
        .sidebar-account-name {
            margin-top: 0.2rem;
            font-size: 0.83rem;
            font-weight: 720;
        }
        .sidebar-account-handle {
            margin-left: 0.35rem;
            font-size: 0.68rem;
            font-weight: 500;
        }
        .sidebar-ready {
            color: #b6cbc5;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.54rem;
            white-space: nowrap;
        }
        .sidebar-nav-heading {
            margin: 0.7rem 0.2rem 0.42rem;
            color: #71958d;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.54rem;
            font-weight: 700;
            letter-spacing: 0.13em;
            text-transform: uppercase;
        }
        .sidebar-nav-group {
            margin: 0.58rem 0.2rem 0.24rem;
            color: #9bb5af;
            font-size: 0.59rem;
            font-weight: 650;
            letter-spacing: 0.04em;
        }
        [data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button {
            min-height: 2.05rem;
            padding: 0.24rem 0.36rem;
            border-color: transparent;
            border: 1px solid transparent;
            border-radius: 8px;
            background: transparent;
            color: #c8d7d3;
            font-family: "Avenir Next Condensed", "DIN Alternate", "PingFang SC", sans-serif;
            font-size: 0.64rem;
            font-weight: 640;
            line-height: 1.15;
            text-align: left;
        }
        [data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button p {
            width: 100%;
            white-space: nowrap;
            text-align: left;
        }
        [data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button:hover {
            border-color: rgba(214, 235, 229, 0.36);
            background: rgba(255, 255, 255, 0.085);
            color: #ffffff;
            box-shadow: 0 7px 16px rgba(0, 0, 0, 0.10);
            transform: translateX(4px) translateY(-1px);
        }
        [data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button[kind="primary"],
        [data-testid="stSidebar"] [class*="st-key-sidebar_nav_"]
            button[data-testid="stBaseButton-primary"] {
            border: 1px solid rgba(255, 255, 255, 0.72);
            border-radius: 8px;
            background:
                radial-gradient(circle at 15% 15%, rgba(255,255,255,0.20), transparent 42%),
                linear-gradient(135deg, #0c6b62 0%, #173f4d 100%);
            color: #ffffff;
            box-shadow:
                inset 0 0 0 1px rgba(255, 255, 255, 0.34),
                0 9px 20px rgba(0, 0, 0, 0.20);
            transform: translateX(3px);
            animation: nav-selected-in 220ms cubic-bezier(0.2, 0.8, 0.2, 1) both;
        }
        [data-testid="stSidebar"] [class*="st-key-sidebar_nav_"]
            button[data-testid="stBaseButton-primary"] p {
            color: #ffffff !important;
        }
        [data-testid="stSidebar"] [data-testid="stExpander"] {
            margin-top: 0.75rem;
            border-color: rgba(219, 235, 229, 0.10);
            background: rgba(255, 255, 255, 0.02);
        }
        [data-testid="stSidebar"] [data-testid="stExpander"] summary p {
            color: #b9ccc7;
            font-size: 0.7rem;
        }
        [data-testid="stSidebar"] [data-testid="stToggle"] {
            margin: 0.3rem 0 0.4rem;
        }

        .page-intro {
            margin: 0 0 0.95rem;
            padding: 0.05rem 0 0.82rem 0.9rem;
            border-left: 2px solid #b47b3f;
            border-bottom: 1px solid var(--line);
            animation: workspace-rise 420ms cubic-bezier(0.2, 0.8, 0.2, 1) both;
        }
        .page-intro-eyebrow {
            color: #6b7f79;
        }
        .page-intro h2 {
            margin-top: 0.1rem;
            font-size: clamp(1.82rem, 2.15vw, 2.22rem);
        }
        .page-intro p {
            margin-top: 0.22rem;
            color: #5c6e6b;
        }

        .assessment-hero {
            position: relative;
            overflow: hidden;
            margin: 0 0 0.95rem;
            padding: 1.3rem 1.4rem 0;
            border: 1px solid #cbd8d2;
            border-radius: 7px;
            background: #ffffff;
            box-shadow: 0 12px 32px rgba(18, 49, 47, 0.055);
            animation: workspace-rise 460ms cubic-bezier(0.2, 0.8, 0.2, 1) 45ms both;
        }
        .assessment-hero::before {
            content: "";
            position: absolute;
            inset: 0 auto auto 0;
            width: 100%;
            height: 3px;
            background: #b47b3f;
        }
        .assessment-hero-grid {
            grid-template-columns: minmax(0, 1.38fr) minmax(285px, 0.62fr);
            gap: 2.2rem;
        }
        .assessment-title-row h2 {
            margin-top: 0.02rem;
            font-size: clamp(2.55rem, 3.4vw, 3.55rem);
            letter-spacing: -0.01em;
        }
        .assessment-hero-main > p {
            max-width: 43rem;
            margin-top: 0.55rem;
            color: #5d706c;
            font-size: 0.88rem;
        }
        .assessment-local-badge {
            border-color: #d5dfda;
            background: #f6f8f5;
            color: #42635d;
        }
        .assessment-evidence-panel {
            padding: 0.9rem 0.95rem 0.85rem;
            border: 0;
            border-radius: 5px;
            background: #153a37;
            animation: evidence-panel-in 420ms cubic-bezier(0.2, 0.8, 0.2, 1)
                90ms both;
        }
        .evidence-panel-label {
            color: #8fb4aa;
        }
        .evidence-panel-row {
            grid-template-columns: 1.6rem minmax(0, 1fr) auto;
            gap: 0.55rem;
            padding: 0.62rem 0;
            border-bottom-color: rgba(220, 235, 229, 0.12);
            animation: evidence-row-in 280ms cubic-bezier(0.2, 0.8, 0.2, 1) both;
        }
        .evidence-panel-row:nth-of-type(2) {
            animation-delay: 145ms;
        }
        .evidence-panel-row:nth-of-type(3) {
            animation-delay: 190ms;
        }
        .evidence-panel-row:nth-of-type(4) {
            animation-delay: 235ms;
        }
        .evidence-panel-row:nth-of-type(5) {
            animation-delay: 280ms;
        }
        .evidence-panel-row b {
            color: #d8a564;
        }
        .evidence-panel-row span {
            color: #f2f7f5;
        }
        .evidence-panel-row small {
            color: #a8c7be;
        }
        .assessment-steps {
            margin: 1.05rem -1.4rem 0;
            padding: 0 1.4rem;
            border-top: 1px solid #d7e0dc;
            border-bottom: 0;
            background: #f7f8f5;
        }
        .assessment-steps span {
            color: #536965;
        }

        .st-key-assessment_setup_panel [data-testid="stVerticalBlockBorderWrapper"] {
            padding: 1rem 1.05rem 0.72rem;
            border: 1px solid #ccd9d3;
            border-radius: 6px;
            background: #ffffff;
            box-shadow: 0 8px 26px rgba(18, 49, 47, 0.04);
            animation: workspace-rise 360ms cubic-bezier(0.2, 0.8, 0.2, 1) 70ms both;
        }
        .setup-panel-head {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 0.65rem;
        }
        .setup-panel-head strong {
            color: var(--ink);
            font-family: "Songti SC", "STSong", serif;
            font-size: 1.13rem;
        }
        .setup-panel-head span {
            color: #72817e;
            font-size: 0.72rem;
        }
        .assessment-setup-divider {
            height: 1px;
            margin: 0.8rem 0 0.5rem;
            background: #e0e6e3;
        }
        .st-key-assessment_user_panel [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 6px;
            background: #ffffff;
        }
        [data-testid="stMetric"] {
            min-height: 90px;
            border: 1px solid #d3ddd8;
            border-left: 1px solid #d3ddd8;
            border-top: 2px solid #2d7469;
            border-radius: 4px;
            background: #fbfcfa;
        }
        div[data-testid="stMetricValue"] {
            color: #153835;
            font-size: 1.5rem;
        }
        [data-testid="stDataFrame"] {
            border-color: #cbd8d2;
            background: #ffffff;
        }
        div[data-testid="stMetric"] {
            transition:
                border-color 170ms cubic-bezier(0.2, 0.8, 0.2, 1),
                box-shadow 170ms cubic-bezier(0.2, 0.8, 0.2, 1),
                transform 170ms cubic-bezier(0.2, 0.8, 0.2, 1);
        }
        .stButton button:hover,
        .stDownloadButton button:hover {
            box-shadow: 0 7px 18px rgba(18, 49, 47, 0.08);
            transform: translateY(-2px);
        }
        div[data-testid="stMetric"]:hover {
            border-color: #b9cbc4;
            box-shadow: 0 10px 24px rgba(18, 49, 47, 0.07);
            transform: translateY(-2px);
        }
        [data-testid="stChatMessage"] {
            margin: 0 8% 0.55rem 0;
            padding: 0.2rem 0.65rem;
            border: 1px solid #d6e1dc;
            border-left: 3px solid #2f7469;
            border-radius: 6px;
            background: #f8faf8;
            animation: message-in 220ms cubic-bezier(0.2, 0.8, 0.2, 1) both;
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            margin: 0 0 0.55rem 8%;
            border: 0;
            border-right: 3px solid #b47b3f;
            background: #173b3a;
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) p,
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) li {
            color: #f4f8f6;
        }
        [data-testid="stChatInput"] {
            min-height: 3rem;
            padding: 0.2rem;
            border-color: #bacac4;
            border-radius: 6px;
            background: #ffffff;
            box-shadow: 0 9px 24px rgba(18, 49, 47, 0.06);
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: #2f7469;
            box-shadow: 0 0 0 3px rgba(47, 116, 105, 0.10);
        }
        [data-testid="stSpinner"] {
            color: #42655f;
        }
        div[data-testid="stPopoverBody"] {
            transform-origin: top right;
            animation: popover-in 160ms cubic-bezier(0.2, 0.8, 0.2, 1) both;
        }
        [data-testid="stTabs"] button[data-baseweb="tab"]::after {
            transition: transform 180ms cubic-bezier(0.2, 0.8, 0.2, 1);
        }
        [data-testid="stTextInput"] div[data-baseweb="input"],
        [data-testid="stTextArea"] textarea,
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-testid="stNumberInput"] input,
        [data-testid="stChatInput"] {
            transition:
                border-color 160ms ease,
                box-shadow 160ms ease,
                background-color 160ms ease;
        }
        @keyframes workspace-rise {
            from {
                opacity: 0;
                transform: translateY(11px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        @keyframes evidence-panel-in {
            from {
                opacity: 0;
                transform: translateX(8px);
            }
            to {
                opacity: 1;
                transform: translateX(0);
            }
        }
        @keyframes evidence-row-in {
            from {
                opacity: 0;
                transform: translateY(5px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        @keyframes message-in {
            from {
                opacity: 0;
                transform: translateY(4px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        @keyframes popover-in {
            from {
                opacity: 0;
                transform: translateY(-4px) scale(0.985);
            }
            to {
                opacity: 1;
                transform: translateY(0) scale(1);
            }
        }
        @keyframes nav-selected-in {
            from {
                opacity: 0.55;
                transform: translateX(-5px);
            }
            to {
                opacity: 1;
                transform: translateX(1px);
            }
        }
        @keyframes status-dot-in {
            0% {
                opacity: 0.25;
                transform: scale(0.55);
            }
            65% {
                opacity: 1;
                transform: scale(1.22);
            }
            100% {
                opacity: 1;
                transform: scale(1);
            }
        }

        @media (max-width: 1100px) {
            .assessment-hero-grid {
                grid-template-columns: 1fr;
                gap: 1rem;
            }
            .assessment-evidence-panel {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0 1rem;
                border-left: 0;
                border-top: 1px solid #cfdad6;
                padding: 0.8rem 0 0;
            }
            .evidence-panel-label {
                grid-column: 1 / -1;
            }
            .header-evidence {
                display: none;
            }
        }
        @media (max-width: 720px) {
            .block-container {
                padding-left: 1.95rem;
                padding-right: 0.72rem;
                padding-top: 0.78rem;
            }
            [data-testid="stSidebar"][aria-expanded="false"] {
                background: transparent !important;
                box-shadow: none !important;
            }
            [data-testid="stSidebar"][aria-expanded="false"]
                [data-testid="stSidebarContent"] {
                background: transparent !important;
            }
            [data-testid="stExpandSidebarButton"] {
                position: fixed !important;
                top: 0.52rem !important;
                left: 0.52rem !important;
                z-index: 999999 !important;
                width: 2.25rem !important;
                height: 2.25rem !important;
                border: 1px solid var(--line) !important;
                border-radius: 4px !important;
                background: rgba(255, 255, 255, 0.96) !important;
                box-shadow: var(--shadow-sm) !important;
            }
            .st-key-app_header {
                padding: 0.68rem;
            }
            .st-key-app_header [data-testid="stHorizontalBlock"] {
                display: grid !important;
                grid-template-columns: minmax(0, 1fr) auto;
                gap: 0.55rem !important;
                align-items: start;
            }
            .st-key-app_header [data-testid="stColumn"] {
                width: auto !important;
                min-width: 0 !important;
            }
            .st-key-app_header
                [data-testid="stHorizontalBlock"]
                > [data-testid="stColumn"]:nth-child(2) {
                display: none !important;
            }
            .st-key-app_header
                [data-testid="stHorizontalBlock"]
                > [data-testid="stColumn"]:nth-child(3) {
                grid-column: 2 !important;
                grid-row: 1 !important;
                align-self: center;
            }
            .st-key-app_header div[data-testid="stPopover"] button {
                width: auto;
                min-width: 4.35rem;
                height: 2.35rem;
                padding: 0 0.45rem;
            }
            .st-key-app_header {
                margin-bottom: 0.45rem;
            }
            .app-name {
                font-size: 1rem;
            }
            .app-mark {
                width: 36px;
                height: 36px;
            }
            .app-kicker {
                font-size: 0.57rem;
            }
            .page-intro {
                margin-bottom: 0.8rem;
                padding-bottom: 0.72rem;
            }
            .page-intro h2 {
                font-size: 1.58rem;
            }
            .page-intro p {
                font-size: 0.8rem;
            }
            .assessment-hero {
                padding: 1rem 0.85rem 0;
            }
            .assessment-hero-grid {
                gap: 0.8rem;
            }
            .assessment-title-row h2 {
                font-size: 2.2rem;
            }
            .assessment-evidence-panel {
                padding: 0.8rem;
            }
            .assessment-steps {
                margin-inline: -0.85rem;
                padding-inline: 0.85rem;
            }
            .setup-panel-head {
                display: block;
            }
            .setup-panel-head strong {
                display: block;
                white-space: nowrap;
            }
            .setup-panel-head span {
                display: block;
                margin-top: 0.28rem;
            }
            .st-key-assessment_setup_panel [data-testid="stHorizontalBlock"],
            [data-testid="stHorizontalBlock"]:has(.record-detail-kicker),
            [data-testid="stHorizontalBlock"]:has(.st-key-interview_chat_panel),
            [data-testid="stHorizontalBlock"]:has(.st-key-companion_chat_panel),
            [data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"]) {
                display: block !important;
            }
            .st-key-assessment_setup_panel
                [data-testid="stHorizontalBlock"]
                > [data-testid="stColumn"],
            [data-testid="stHorizontalBlock"]:has(.record-detail-kicker)
                > [data-testid="stColumn"],
            [data-testid="stHorizontalBlock"]:has(.st-key-interview_chat_panel)
                > [data-testid="stColumn"],
            [data-testid="stHorizontalBlock"]:has(.st-key-companion_chat_panel)
                > [data-testid="stColumn"],
            [data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"])
                > [data-testid="stColumn"] {
                width: 100% !important;
                min-width: 100% !important;
                margin-bottom: 0.7rem;
            }
            [data-testid="stTabs"] button[data-baseweb="tab"] {
                padding-inline: 0.45rem;
                font-size: 0.8rem;
            }
            .st-key-main_nav [role="radiogroup"] {
                display: flex;
                flex-wrap: nowrap;
                overflow-x: auto;
                scroll-snap-type: x proximity;
            }
            .st-key-main_nav [role="radiogroup"] label {
                flex: 0 0 7.6rem;
                scroll-snap-align: start;
            }
            .st-key-main_nav
                [role="radiogroup"]:has(label:nth-child(13)) {
                flex-wrap: nowrap !important;
                justify-content: flex-start !important;
            }
            .st-key-main_nav
                [role="radiogroup"]:has(label:nth-child(13))
                label {
                flex: 0 0 7.6rem !important;
                max-width: none !important;
            }
            .st-key-main_nav [role="radiogroup"] label {
                min-height: 2.7rem;
            }
            [data-testid="stTabs"] [data-baseweb="tab-list"] {
                flex-wrap: nowrap;
                overflow-x: auto;
                scroll-snap-type: x proximity;
            }
            [data-testid="stTabs"] button[data-baseweb="tab"] {
                flex: 0 0 auto;
                scroll-snap-align: start;
            }
            .assessment-steps {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .assessment-steps span:nth-child(3) {
                border-left: 0;
                border-top: 1px solid var(--line);
            }
            .assessment-steps span:nth-child(4) {
                border-top: 1px solid var(--line);
            }
            .assessment-evidence-panel {
                grid-template-columns: 1fr;
            }
            .evidence-panel-label {
                grid-column: auto;
            }
            .app-name {
                font-size: 1.1rem;
            }
            .app-sub {
                display: none;
            }
            .assessment-title-row h2 {
                font-size: 2rem;
                line-height: 1.18;
            }
            .assessment-local-badge {
                font-size: 0.6rem;
            }
            div[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {
                display: grid !important;
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 0.5rem !important;
            }
            div[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"])
                > [data-testid="stColumn"] {
                width: auto !important;
                min-width: 0 !important;
            }
            div[data-testid="stMetric"] {
                min-height: 78px;
                padding: 0.58rem 0.68rem;
            }
            div[data-testid="stMetricValue"] {
                font-size: 1.2rem;
            }
            div[data-testid="stMetricLabel"] {
                font-size: 0.68rem;
            }
            .stApp
                [data-testid="stHorizontalBlock"]:has(.record-detail-kicker) {
                display: block !important;
            }
            .stApp
                [data-testid="stHorizontalBlock"]:has(.record-detail-kicker)
                > [data-testid="stColumn"] {
                width: 100% !important;
                min-width: 100% !important;
                margin-bottom: 0.8rem;
            }
            .record-detail-head {
                align-items: flex-start;
            }
            .record-detail-name {
                font-size: 1.1rem;
            }
        }
        .st-key-app_header {
            position: sticky;
            top: 0.35rem;
            z-index: 80;
            padding: 0.68rem 0.82rem 0.70rem;
            margin-bottom: 0.45rem;
            border-radius: 10px;
        }
        .st-key-app_header .app-header-title {
            gap: 0.68rem;
        }
        .st-key-app_header .app-mark {
            width: 39px;
            height: 39px;
        }
        .st-key-app_header .app-name {
            font-size: 1.18rem;
        }
        .st-key-app_header .app-sub {
            font-size: 0.73rem;
        }
        .st-key-app_header .header-context {
            width: 100%;
            padding-inline: 0.5rem;
        }
        .st-key-app_header .header-context-page {
            font-size: 1.08rem;
        }
        .st-key-app_header .header-ready {
            padding-left: 0.75rem;
            border-left: 1px solid #d2dfda;
        }
        .st-key-app_header div[data-testid="stPopover"] button {
            min-width: 5.2rem;
            height: 2.2rem;
            padding-inline: 0.78rem;
            border: 1px solid #aebfba;
            border-radius: 999px;
            background: rgba(255,255,255,0.72);
            transition:
                transform 180ms cubic-bezier(0.2, 0.8, 0.2, 1),
                background 180ms ease,
                color 180ms ease,
                box-shadow 180ms ease;
        }
        .st-key-app_header div[data-testid="stPopover"] button:hover {
            background: #173f4d;
            color: #ffffff;
            border-color: #173f4d;
            transform: translateY(-2px) scale(1.025);
            box-shadow: 0 8px 18px rgba(23, 63, 77, 0.18);
        }
        .assessment-hero {
            padding: 0.9rem clamp(0.85rem, 2vw, 1.2rem) 0.78rem;
            margin-bottom: 0.45rem;
        }
        .assessment-hero-grid {
            grid-template-columns: minmax(0, 1.72fr) minmax(235px, 0.52fr);
            gap: 1.25rem;
        }
        .assessment-title-row h2 {
            font-size: clamp(2.05rem, 2.5vw, 2.75rem);
        }
        .assessment-hero-main > p {
            margin-top: 0.35rem;
            font-size: 0.82rem;
        }
        .assessment-evidence-panel {
            padding: 0.62rem 0.72rem 0.58rem;
            border-radius: 8px;
        }
        .evidence-panel-row {
            padding: 0.36rem 0;
        }
        .evidence-panel-label {
            margin-bottom: 0.16rem;
        }
        .assessment-steps {
            margin-top: 0.48rem;
            margin-inline: 0;
            padding-inline: 0;
        }
        .assessment-steps span {
            padding-block: 0.42rem;
            font-size: 0.73rem;
        }
        .st-key-assessment_setup_panel
            [data-testid="stVerticalBlockBorderWrapper"] {
            padding: 0.72rem 0.88rem 0.60rem;
        }
        .setup-panel-head {
            margin-bottom: 0.38rem;
        }
        .setup-panel-head strong {
            font-size: 1.02rem;
        }
        .setup-panel-head span {
            font-size: 0.67rem;
        }
        .assessment-setting-label {
            color: #294b4d;
            font-size: 0.80rem;
            font-weight: 740;
        }
        .assessment-setting-copy {
            min-height: 1.65rem;
            margin: 0.12rem 0 0.34rem;
            color: #6b7b7d;
            font-size: 0.68rem;
            line-height: 1.45;
        }
        @media (prefers-reduced-motion: reduce) {
            .page-intro,
            .assessment-hero,
            .assessment-evidence-panel,
            .evidence-panel-row,
            .st-key-assessment_setup_panel [data-testid="stVerticalBlockBorderWrapper"],
            div[data-testid="stPopoverBody"],
            [data-testid="stChatMessage"] {
                animation: none !important;
            }
            .header-ready i,
            .sidebar-ready i,
            [data-testid="stSidebar"]
                [class*="st-key-sidebar_nav_"]
                button[data-testid="stBaseButton-primary"] {
                animation: none !important;
            }
            .app-mark,
            .sidebar-visual,
            .sidebar-visual img,
            div[data-testid="stMetric"],
            .stButton button,
            .stDownloadButton button,
            .stFormSubmitButton button,
            [data-testid="stTabs"] button[data-baseweb="tab"],
            [data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button,
            [data-testid="stSidebar"][aria-expanded="true"]
                button[data-testid="stBaseButton-headerNoPadding"],
            .st-key-main_nav [role="radiogroup"] label,
            [data-testid="stChatMessage"] {
                transition: none !important;
            }
            .app-mark:hover,
            .sidebar-visual:hover,
            .sidebar-visual:hover img,
            div[data-testid="stMetric"]:hover,
            .stButton button:hover,
            .stButton button:active,
            [data-testid="stSidebar"][aria-expanded="true"]
                button[data-testid="stBaseButton-headerNoPadding"]:hover,
            .st-key-main_nav [role="radiogroup"] label:hover,
            .st-key-main_nav [role="radiogroup"] label:has(input:checked),
            .st-key-main_nav [aria-checked="true"] {
                transform: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_care_css() -> None:
    care_mode = st.session_state.get("care_mode_toggle", False)
    if not care_mode:
        return
    st.markdown(
        """
        <style>
        .stApp {
            font-size: 1.22rem !important;
        }
        .block-container {
            max-width: 1600px;
        }
        .app-name {
            font-size: 1.5rem;
        }
        p, li, .stMarkdown, .stCaption {
            font-size: 1.1rem !important;
            line-height: 1.65;
        }
        .stButton button,
        .stDownloadButton button,
        .stFormSubmitButton button,
        button[data-testid="stBaseButton-secondary"],
        button[data-testid="stBaseButton-primary"] {
            min-height: 56px !important;
            font-size: 1.1rem !important;
            border-radius: 12px !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.9rem !important;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 1rem !important;
        }
        [data-testid="stChatMessage"] p {
            font-size: 1.12rem !important;
        }
        [data-testid="stSidebar"] {
            font-size: 1.12rem !important;
        }
        [data-testid="stRadio"] label {
            font-size: 1.15rem !important;
            padding: 0.35rem 0.8rem;
            border-radius: 10px;
        }
        .user-card-name {
            font-size: 1.25rem;
        }
        .factor-label, .factor-value {
            font-size: 1.1rem;
        }
        .risk-badge {
            font-size: 1.12rem;
            padding: 0.5rem 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def speak_text(text: str) -> None:
    payload = json.dumps(str(text), ensure_ascii=False)
    components.html(
        f"""
        <script>
        const utterance = new SpeechSynthesisUtterance({payload});
        utterance.lang = "zh-CN";
        utterance.rate = 0.92;
        utterance.pitch = 1.0;
        speechSynthesis.cancel();
        speechSynthesis.speak(utterance);
        </script>
        """,
        height=0,
        width=0,
    )


def navigate_to(tab_label: str) -> None:
    st.session_state.pending_main_nav = tab_label
    st.session_state.admin_console_page = "工作台"
    st.rerun()


def apply_tab_navigation() -> None:
    target = st.session_state.pop("pending_main_nav", None)
    if not target:
        target = st.session_state.pop("navigate_to", None)
    if not target:
        return
    st.session_state.main_nav = str(target)


def lock_chinese_language() -> None:
    components.html(
        """
        <script>
        var root = window.parent && window.parent.document
          ? window.parent.document
          : document;
        root.documentElement.setAttribute("lang", "zh-CN");
        root.body.setAttribute("translate", "no");
        </script>
        """,
        height=0,
        width=0,
    )


def apply_sidebar_toggle_request() -> None:
    if not st.session_state.pop("_toggle_sidebar_requested", False):
        return
    components.html(
        """
        <script>
        const root = window.parent && window.parent.document
          ? window.parent.document
          : document;
        const sidebar = root.querySelector('[data-testid="stSidebar"]');
        const collapsed = sidebar?.getAttribute('aria-expanded') === 'false';
        const toggle = collapsed
          ? root.querySelector('[data-testid="stExpandSidebarButton"]')
          : sidebar?.querySelector('button[data-testid="stBaseButton-headerNoPadding"]');
        if (toggle) toggle.click();
        </script>
        """,
        height=0,
        width=0,
    )


def install_sidebar_recovery_control() -> None:
    components.html(
        """
        <script>
        const win = window.parent;
        const root = win.document;
        let button = root.getElementById("dsh-sidebar-restore");
        if (!button) {
          button = root.createElement("button");
          button.id = "dsh-sidebar-restore";
          button.type = "button";
          button.className = "dsh-sidebar-restore";
          button.setAttribute("aria-label", "展开侧栏");
          button.title = "展开侧栏";
          button.textContent = "›  展开";
          button.addEventListener("click", () => {
            const sidebar = root.querySelector('[data-testid="stSidebar"]');
            const collapsed =
              sidebar?.getAttribute("aria-expanded") === "false";
            const toggle = collapsed
              ? root.querySelector('[data-testid="stExpandSidebarButton"]')
              : sidebar?.querySelector(
                  'button[data-testid="stBaseButton-headerNoPadding"]'
                );
            if (toggle) toggle.click();
          });
          root.body.appendChild(button);
        }
        const sync = () => {
          const sidebar = root.querySelector('[data-testid="stSidebar"]');
          const collapsed =
            sidebar?.getAttribute("aria-expanded") === "false";
          button.style.display = collapsed ? "flex" : "none";
        };
        if (win.__dshSidebarRecoveryObserver) {
          win.__dshSidebarRecoveryObserver.disconnect();
        }
        win.__dshSidebarRecoveryObserver = new MutationObserver(sync);
        win.__dshSidebarRecoveryObserver.observe(root.body, {
          subtree: true,
          attributes: true,
          attributeFilter: ["aria-expanded"],
        });
        sync();
        </script>
        """,
        height=0,
        width=0,
    )


def render_header(
    show_admin_menu: bool = False,
    admin_console_page: str = "工作台",
    current_page: str = "风险评估",
    is_admin: bool = False,
    menu_nav_groups: list[tuple[str, list[str]]] | None = None,
) -> None:
    status = st.session_state.get("_system_status") or backend.status()
    st.session_state._system_status = status
    logo_path = PROJECT_ROOT / "webapp" / "assets" / "logo-mark.svg"
    logo_mark = ""
    if logo_path.exists():
        logo_data = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        logo_mark = f'<img src="data:image/svg+xml;base64,{logo_data}" alt="">'
    rows = [
        ("CHARLS 标准表", status.get("charls_ready", False), "已就绪", "待生成"),
        (
            "CHARLS Wave 5",
            status.get("charls_wave5_ready", False),
            "已接入",
            "待构建",
        ),
        (
            "CHARLS Wave 6",
            status.get("charls_wave6_ready", False),
            "已构建",
            "已授权待构建",
        ),
        ("表格基线", status.get("tabular_report", False), "已训练", "未训练"),
        ("MPDD 特征", status.get("mpdd_ready", False), "已就绪", "待构建"),
        ("CMDC 外部验证", status.get("cmdc_ready", False), "已就绪", "待构建"),
        (
            "CMDC 稳健性",
            status.get("cmdc_advanced_ready", False),
            "已完成",
            "待分析",
        ),
        (
            "CMDC 锁定留出",
            status.get("cmdc_holdout_ready", False),
            "已完成",
            "待验证",
        ),
        (
            "MODMA 辅助语音",
            status.get("modma_ready", False),
            "已接入",
            "待接入",
        ),
        (
            "MODMA 迁移验证",
            status.get("modma_transfer_ready", False),
            "已完成",
            "待运行",
        ),
        (
            "问询意图模型",
            status.get("dialogue_intent_model", False),
            "已加载",
            "未训练",
        ),
        (
            "响应策略模型",
            status.get("dialogue_response_policy_model", False),
            "已加载",
            "未训练",
        ),
        (
            "增量验证",
            status.get("incremental_validation_ready", False),
            "已完成",
            "待运行",
        ),
        (
            "伦理安全审计",
            status.get("ethics_audit_passed", False),
            "已通过",
            "待检查",
        ),
        (
            "医学知识库",
            status.get("medical_kb_ready", False),
            f"{status.get('medical_kb_topics', 0)} 个主题",
            "待导入",
        ),
        ("后端 API", status.get("connected", False), "已连接", "本地直连"),
    ]
    status_rows = "".join(
        f'<div class="admin-status-row">'
        f'<span class="admin-status-key">{label}</span>'
        f'<span class="admin-status-value {("ok" if ok else "wait")}">'
        f"{ok_text if ok else wait_text}</span></div>"
        for label, ok, ok_text, wait_text in rows
    )
    ready_count = sum(1 for _, ok, _, _ in rows if ok)
    with st.container(key="app_header"):
        if show_admin_menu:
            title_col, context_col, controls_col = st.columns(
                [4.65, 3.95, 1.40],
                vertical_alignment="center",
            )
        else:
            title_col, context_col = st.columns(
                [7.0, 3.0],
                vertical_alignment="center",
            )
            controls_col = None
        with title_col:
            st.markdown(
                f"""
                <div class="app-header-title">
                    <div class="app-mark">{logo_mark}</div>
                    <div>
                        <div class="app-kicker">Clinical research workspace</div>
                        <div class="app-name">老年抑郁风险筛查</div>
                        <div class="app-sub">对话 · 量表 · 多模态证据</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with context_col:
            st.markdown(
                f"""
                <div class="header-context">
                    <div>
                        <div class="header-context-label">Current workspace</div>
                        <div class="header-context-page">{current_page}</div>
                    </div>
                    <div class="header-ready">
                        <span><i></i>系统就绪</span>
                        <small>{ready_count:02d} / {len(rows):02d} 证据源</small>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        if controls_col is not None:
            with controls_col:
                last_sync = st.session_state.get("_last_sync_at")
                menu_help = "管理菜单与数据状态；每 10 秒自动同步"
                if last_sync:
                    menu_help += f"，上次 {last_sync}"
                with st.popover("☰ 菜单", help=menu_help):
                    if st.button(
                        "显示 / 隐藏侧栏",
                        key="header_sidebar_toggle",
                        width="stretch",
                    ):
                        st.session_state._toggle_sidebar_requested = True
                        st.rerun()
                    st.divider()
                    st.caption("管理菜单 · 状态每 10 秒自动同步")
                    menu_items = [("工作台", "工作台")]
                    if is_admin:
                        menu_items.append(("账户管理", "账号管理"))
                        menu_items.append(("对话评测", "对话评测"))
                    menu_items.extend(
                        [
                            ("个人主页", "个人主页"),
                            ("系统说明", "系统说明"),
                        ]
                    )
                    menu_cols = st.columns(2)
                    for index, (label, page_name) in enumerate(menu_items):
                        with menu_cols[index % 2]:
                            if st.button(
                                label,
                                key=f"admin_menu_{page_name}",
                                width="stretch",
                                type=(
                                    "primary"
                                    if admin_console_page == page_name
                                    else "secondary"
                                ),
                            ):
                                st.session_state.admin_console_page = page_name
                                st.rerun()
                    st.divider()
                    st.markdown("#### 功能模块")
                    module_options = [
                        label
                        for _, labels in (menu_nav_groups or [])
                        for label in labels
                    ]
                    if module_options:
                        selected_module = st.selectbox(
                            "功能模块",
                            module_options,
                            index=(
                                module_options.index(current_page)
                                if current_page in module_options
                                else 0
                            ),
                            format_func=format_nav_label,
                            key="header_module_select",
                            label_visibility="collapsed",
                        )
                        if st.button(
                            "打开所选模块",
                            key="header_module_open",
                            width="stretch",
                            type="primary",
                        ):
                            st.session_state.main_nav = selected_module
                            st.session_state.admin_console_page = "工作台"
                            st.rerun()
                    if is_admin:
                        st.divider()
                        st.markdown("#### 数据状态")
                        st.markdown(
                            f'<div class="admin-status-grid">{status_rows}</div>',
                            unsafe_allow_html=True,
                        )
                        prompt_versions = status.get("prompt_versions") or {}
                        if prompt_versions or status.get("tabular_models"):
                            prompt_text = (
                                f"Prompt：{prompt_versions.get('interview', '-')} / "
                                f"{prompt_versions.get('companion', '-')}"
                                if prompt_versions
                                else ""
                            )
                            model_text = (
                                f"表格模型：{status.get('tabular_models')} 个"
                                if status.get("tabular_models")
                                else ""
                            )
                            st.caption(
                                " · ".join(
                                    item
                                    for item in [prompt_text, model_text]
                                    if item
                                )
                            )


INTERVIEW_GREETING = "您好，我先陪您慢慢聊一会儿。不用着急，想到哪说到哪。\n\n最近这一周，您晚上睡得好吗？会不会半夜醒、醒得早，或者白天总没精神？"
COMPANION_GREETING = "您好呀，今天过得怎么样？咱们可以随便聊聊，说说天气、家里的事、吃的饭，或者心里想说的话。"

SYNC_CACHE_KEYS = [
    "tabular_report",
    "imbalance_report",
    "fusion_report",
    "temporal_report",
    "longitudinal_report",
    "multimodal_report",
    "multimodal_subject_report",
    "mpdd_advanced_reports",
    "mpdd_df",
    "mpdd_inference_result",
    "cmdc_report",
    "cmdc_summary",
    "user_list",
    "_system_status",
]

NAV_CODES = {
    "风险评估": "RISK",
    "用户记录": "CASES",
    "养老调查数据": "CHARLS",
    "多模态数据": "MODAL",
    "模拟数据": "SYNTHETIC",
    "不平衡对比": "BALANCE",
    "融合校准": "FUSION",
    "数据平衡处理": "REBALANCE",
    "增量验证": "EVIDENCE",
    "统计校正": "CALIBRATION",
    "数据健康": "QUALITY",
    "数据优化": "CACHE",
    "后台任务": "JOBS",
    "个人主页": "PROFILE",
    "系统说明": "ABOUT",
}

ADMIN_NAV_GROUPS = [
    ("筛查工作台", ["风险评估", "用户记录"]),
    (
        "研究与数据",
        ["养老调查数据", "多模态数据", "模拟数据", "数据平衡处理"],
    ),
    (
        "模型与证据",
        ["不平衡对比", "融合校准", "增量验证", "统计校正", "数据健康"],
    ),
    ("系统运行", ["数据优化", "后台任务"]),
]

USER_NAV_GROUPS = [
    ("个人工作台", ["风险评估", "用户记录", "个人主页", "系统说明"]),
]

def format_nav_label(label: str) -> str:
    code = NAV_CODES.get(label)
    return f"{label}\n{code}" if code else label


def format_sidebar_nav_label(label: str) -> str:
    code = NAV_CODES.get(label, "")
    return f"{label}  {code}".strip()


def render_page_intro(title: str, kicker: str, description: str) -> None:
    st.markdown(
        f"""
        <section class="page-intro">
            <div class="page-intro-eyebrow">{kicker}</div>
            <h2>{title}</h2>
            <p>{description}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def prime_backend_version() -> None:
    try:
        info = backend.backend_version()
    except Exception:
        return
    version = str(info.get("backend_version") or "")
    data_sig = str(info.get("data_signature") or "")
    if version or data_sig:
        st.session_state._backend_version_seen = version
        st.session_state._backend_data_seen = data_sig
        st.session_state._backend_started_at = info.get("backend_started_at", "")
        st.session_state._last_sync_at = datetime.now().strftime("%H:%M:%S")


@st.fragment(run_every=10)
def auto_sync_backend() -> None:
    try:
        info = backend.backend_version()
    except Exception:
        return
    version = str(info.get("backend_version") or "")
    data_sig = str(info.get("data_signature") or "")
    current = (version, data_sig)
    seen = (
        str(st.session_state.get("_backend_version_seen") or ""),
        str(st.session_state.get("_backend_data_seen") or ""),
    )
    if (not version and not data_sig) or current == seen:
        return
    st.session_state._backend_version_seen = version
    st.session_state._backend_data_seen = data_sig
    st.session_state._backend_started_at = info.get("backend_started_at", "")
    st.session_state._last_sync_at = datetime.now().strftime("%H:%M:%S")
    st.cache_data.clear()
    for key in SYNC_CACHE_KEYS:
        st.session_state.pop(key, None)
    st.toast("检测到后端或数据更新，已自动同步")
    st.rerun()


def init_state() -> None:
    account = st.session_state.get("auth_account") or {}
    is_admin = account.get("role") == "admin"
    default_messages = [{"role": "assistant", "text": INTERVIEW_GREETING}]
    if "messages" not in st.session_state:
        st.session_state.messages = default_messages
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"webapp-{uuid.uuid4().hex}"
    if "agent_cues" not in st.session_state:
        st.session_state.agent_cues = []
    if "safety_alert" not in st.session_state:
        st.session_state.safety_alert = False
    if "agent_engine" not in st.session_state:
        st.session_state.agent_engine = "local"
    if "agent_llm_error" not in st.session_state:
        st.session_state.agent_llm_error = None
    if "agent_memory" not in st.session_state:
        st.session_state.agent_memory = {}
    if "agent_memory_summary" not in st.session_state:
        st.session_state.agent_memory_summary = ""
    if "agent_latency_ms" not in st.session_state:
        st.session_state.agent_latency_ms = 0
    if "agent_reason" not in st.session_state:
        st.session_state.agent_reason = ""
    if "agent_clinical_alert" not in st.session_state:
        st.session_state.agent_clinical_alert = None
    if "agent_scale_evidence" not in st.session_state:
        st.session_state.agent_scale_evidence = []
    if "agent_covered_topics" not in st.session_state:
        st.session_state.agent_covered_topics = []
    if "agent_focus" not in st.session_state:
        st.session_state.agent_focus = ""
    if "agent_positive_context" not in st.session_state:
        st.session_state.agent_positive_context = ""
    if "agent_protective_factors" not in st.session_state:
        st.session_state.agent_protective_factors = []
    if "agent_alliance_repair_count" not in st.session_state:
        st.session_state.agent_alliance_repair_count = 0
    if "agent_accepted_actions" not in st.session_state:
        st.session_state.agent_accepted_actions = []
    if "agent_guidance_titles" not in st.session_state:
        st.session_state.agent_guidance_titles = []
    if "agent_safety_plan_status" not in st.session_state:
        st.session_state.agent_safety_plan_status = ""
    if "agent_clinical_findings" not in st.session_state:
        st.session_state.agent_clinical_findings = {}
    if "agent_clinical_summary" not in st.session_state:
        st.session_state.agent_clinical_summary = ""
    if "agent_support_preference" not in st.session_state:
        st.session_state.agent_support_preference = ""
    if "agent_general_medical_title" not in st.session_state:
        st.session_state.agent_general_medical_title = ""
    if "agent_medical_sources" not in st.session_state:
        st.session_state.agent_medical_sources = []
    if "conversation_mode" not in st.session_state:
        st.session_state.conversation_mode = "interview"
    if "conversation_mode_selector" not in st.session_state:
        st.session_state.conversation_mode_selector = st.session_state.conversation_mode
    if "assessment_stage" not in st.session_state:
        st.session_state.assessment_stage = "setup"
    if "assessment_prefill" not in st.session_state:
        st.session_state.assessment_prefill = None
    if "companion_messages" not in st.session_state:
        st.session_state.companion_messages = [{"role": "assistant", "text": COMPANION_GREETING}]
    if "companion_session_id" not in st.session_state:
        st.session_state.companion_session_id = f"companion-{uuid.uuid4().hex}"
    if "companion_cues" not in st.session_state:
        st.session_state.companion_cues = []
    if "companion_safety_alert" not in st.session_state:
        st.session_state.companion_safety_alert = False
    if "companion_engine" not in st.session_state:
        st.session_state.companion_engine = "local"
    if "companion_llm_error" not in st.session_state:
        st.session_state.companion_llm_error = None
    if "companion_memory" not in st.session_state:
        st.session_state.companion_memory = {}
    if "companion_memory_summary" not in st.session_state:
        st.session_state.companion_memory_summary = ""
    if "companion_latency_ms" not in st.session_state:
        st.session_state.companion_latency_ms = 0
    if "companion_reason" not in st.session_state:
        st.session_state.companion_reason = ""
    if "companion_clinical_alert" not in st.session_state:
        st.session_state.companion_clinical_alert = None
    if "companion_scale_evidence" not in st.session_state:
        st.session_state.companion_scale_evidence = []
    if "companion_focus" not in st.session_state:
        st.session_state.companion_focus = ""
    if "companion_positive_context" not in st.session_state:
        st.session_state.companion_positive_context = ""
    if "companion_protective_factors" not in st.session_state:
        st.session_state.companion_protective_factors = []
    if "companion_alliance_repair_count" not in st.session_state:
        st.session_state.companion_alliance_repair_count = 0
    if "companion_accepted_actions" not in st.session_state:
        st.session_state.companion_accepted_actions = []
    if "companion_guidance_titles" not in st.session_state:
        st.session_state.companion_guidance_titles = []
    if "companion_safety_plan_status" not in st.session_state:
        st.session_state.companion_safety_plan_status = ""
    if "companion_clinical_findings" not in st.session_state:
        st.session_state.companion_clinical_findings = {}
    if "companion_clinical_summary" not in st.session_state:
        st.session_state.companion_clinical_summary = ""
    if "companion_support_preference" not in st.session_state:
        st.session_state.companion_support_preference = ""
    if "companion_general_medical_title" not in st.session_state:
        st.session_state.companion_general_medical_title = ""
    if "companion_medical_sources" not in st.session_state:
        st.session_state.companion_medical_sources = []
    if is_admin:
        if "tabular_report" not in st.session_state:
            st.session_state.tabular_report = None
        if "imbalance_report" not in st.session_state:
            st.session_state.imbalance_report = None
        if "fusion_report" not in st.session_state:
            st.session_state.fusion_report = None
        if "temporal_report" not in st.session_state:
            st.session_state.temporal_report = None
        if "longitudinal_report" not in st.session_state:
            st.session_state.longitudinal_report = None
        if "multimodal_report" not in st.session_state:
            st.session_state.multimodal_report = None
        if "multimodal_subject_report" not in st.session_state:
            st.session_state.multimodal_subject_report = None
        if "mpdd_advanced_reports" not in st.session_state:
            st.session_state.mpdd_advanced_reports = None
        if "mpdd_inference_result" not in st.session_state:
            st.session_state.mpdd_inference_result = None
        if "mpdd_df" not in st.session_state:
            st.session_state.mpdd_df = None
        if "cmdc_report" not in st.session_state:
            st.session_state.cmdc_report = None
        if "cmdc_summary" not in st.session_state:
            st.session_state.cmdc_summary = None
    if "active_user_id" not in st.session_state:
        st.session_state.active_user_id = None
    if "selected_user_id" not in st.session_state:
        st.session_state.selected_user_id = None
    if "user_list" not in st.session_state:
        st.session_state.user_list = backend.list_users()
    if "age" not in st.session_state:
        st.session_state["age"] = 74
    if "gender" not in st.session_state:
        st.session_state["gender"] = "女"
    if "marital" not in st.session_state:
        st.session_state["marital"] = "有伴侣"
    if "comorbidity" not in st.session_state:
        st.session_state["comorbidity"] = 2
    if "sleep_quality" not in st.session_state:
        st.session_state["sleep_quality"] = 2
    if "self_health" not in st.session_state:
        st.session_state["self_health"] = 3
    if "care_mode" not in st.session_state:
        st.session_state.care_mode = False
    if "cloud_consent" not in st.session_state:
        st.session_state.cloud_consent = False
    if "last_saved_signature" not in st.session_state:
        st.session_state.last_saved_signature = None


HIGH_RISK_DEMO = [
    ("user", "睡不着，经常到半夜醒，早上起来也没精神。"),
    ("user", "以前喜欢下棋，现在不想动，觉得什么都没意思。"),
    ("user", "腰疼、没力气，不想出门，总觉得自己拖累家里人。"),
    ("user", "心里难受，有时候觉得活着没盼头，不过没有别的想法。"),
]

SCALE_LABELS = {
    "cesd10": "流调中心抑郁量表（CES-D-10）",
    "phq9": "患者健康问卷（PHQ-9）",
    "gds15": "老年抑郁量表（GDS-15）",
    "hamd24": "汉密尔顿量表（HAMD-24）",
}
SCALE_SELECT_LABELS = {
    "cesd10": "CES-D-10｜流调中心量表",
    "phq9": "PHQ-9｜患者健康问卷",
    "gds15": "GDS-15｜老年抑郁量表",
    "hamd24": "HAMD-24｜汉密尔顿量表",
}

SCALE_ITEMS = {
    "cesd10": [
        "我因一些小事而烦恼",
        "我做事时很难集中注意力",
        "我感到情绪低落",
        "我觉得做任何事都很费劲",
        "我对未来抱有希望",
        "我感到害怕",
        "我睡眠不安稳",
        "我觉得很开心",
        "我感到孤独",
        "我觉得自己无法振作起来",
    ],
    "phq9": [
        "做事时提不起劲或没有兴趣",
        "感到心情低落、沮丧或绝望",
        "入睡困难、睡不安稳或睡眠过多",
        "感觉疲倦或没有活力",
        "食欲不振或吃太多",
        "觉得自己很糟，或觉得自己很失败，或让自己、家人失望",
        "对事物专注有困难，例如看报纸或看电视时",
        "动作或说话速度缓慢到别人已经察觉，或变得比平日更烦躁或坐立不安",
        "有不如死掉或用某种方式伤害自己的念头",
    ],
    "gds15": [
        "你对生活基本上满意吗？",
        "你是否放弃了许多活动和兴趣？",
        "你是否觉得生活空虚？",
        "你是否常感到厌倦？",
        "你对未来是否抱有希望？",
        "你是否因为脑子里想个不停而无法入睡？",
        "你是否大部分时间都感到愉快？",
        "你是否经常感到无助？",
        "你是否宁愿待在家里，而不愿外出做事？",
        "你是否觉得自己的记忆力比大多数人差？",
        "你是否认为现在活着真好？",
        "你是否觉得生活毫无价值？",
        "你是否觉得精力充沛？",
        "你是否觉得自己的处境没有希望？",
        "你是否觉得大多数人比你富有？",
    ],
    "hamd24": [
        "抑郁情绪",
        "罪恶感",
        "自杀",
        "入睡困难",
        "睡眠不深",
        "早醒",
        "工作和兴趣",
        "阻滞",
        "激越",
        "精神性焦虑",
        "躯体性焦虑",
        "胃肠道症状",
        "全身症状",
        "性症状",
        "疑病",
        "体重减轻",
        "自知力",
        "日夜变化",
        "人格解体或现实解体",
        "偏执症状",
        "强迫症状",
        "能力减退感",
        "绝望感",
        "自卑感",
    ],
}

SCALE_LEVEL_LABELS = {
    "normal": "正常",
    "depression_risk": "抑郁风险",
    "mild": "轻度",
    "moderate": "中度",
    "moderately_severe": "中重度",
    "severe": "重度",
}


def reset_conversation() -> None:
    backend.agent_reset(st.session_state.get("session_id"), "interview")
    st.session_state.messages = [
        {
            "role": "assistant",
            "text": INTERVIEW_GREETING,
        }
    ]
    st.session_state.session_id = f"webapp-{uuid.uuid4().hex}"
    st.session_state.agent_cues = []
    st.session_state.agent_topic = ""
    st.session_state.safety_alert = False
    st.session_state.agent_engine = "local"
    st.session_state.agent_llm_error = None
    st.session_state.agent_memory = {}
    st.session_state.agent_covered_topics = []
    st.session_state.agent_skipped_topics = []
    st.session_state.agent_memory_summary = ""
    st.session_state.agent_latency_ms = 0
    st.session_state.agent_reason = ""
    st.session_state.agent_clinical_alert = None
    st.session_state.agent_scale_evidence = []
    st.session_state.agent_focus = ""
    st.session_state.agent_positive_context = ""
    st.session_state.agent_protective_factors = []
    st.session_state.agent_alliance_repair_count = 0
    st.session_state.agent_accepted_actions = []
    st.session_state.agent_guidance_titles = []
    st.session_state.agent_safety_plan_status = ""
    st.session_state.agent_clinical_findings = {}
    st.session_state.agent_clinical_summary = ""
    st.session_state.agent_support_preference = ""
    st.session_state.agent_general_medical_title = ""
    st.session_state.agent_medical_sources = []
    st.session_state.agent_clinical_agenda = []
    st.session_state.pop("interview_pending_input", None)


def reset_companion_conversation() -> None:
    backend.agent_reset(st.session_state.get("companion_session_id"), "companion")
    st.session_state.companion_messages = [{"role": "assistant", "text": COMPANION_GREETING}]
    st.session_state.companion_session_id = f"companion-{uuid.uuid4().hex}"
    st.session_state.companion_cues = []
    st.session_state.companion_safety_alert = False
    st.session_state.companion_engine = "local"
    st.session_state.companion_llm_error = None
    st.session_state.companion_memory = {}
    st.session_state.companion_memory_summary = ""
    st.session_state.companion_latency_ms = 0
    st.session_state.companion_reason = ""
    st.session_state.companion_clinical_alert = None
    st.session_state.companion_scale_evidence = []
    st.session_state.companion_focus = ""
    st.session_state.companion_positive_context = ""
    st.session_state.companion_protective_factors = []
    st.session_state.companion_alliance_repair_count = 0
    st.session_state.companion_accepted_actions = []
    st.session_state.companion_guidance_titles = []
    st.session_state.companion_safety_plan_status = ""
    st.session_state.companion_clinical_findings = {}
    st.session_state.companion_clinical_summary = ""
    st.session_state.companion_support_preference = ""
    st.session_state.companion_general_medical_title = ""
    st.session_state.companion_medical_sources = []


def sync_conversation_mode() -> None:
    selected = st.session_state.get("conversation_mode_selector")
    if selected in {"interview", "companion"}:
        st.session_state.conversation_mode = selected


def profile_to_state(user: dict) -> None:
    st.session_state["age"] = int(user.get("age") or 74)
    st.session_state["gender"] = "女" if user.get("gender") != "male" else "男"
    st.session_state["marital"] = (
        "有伴侣" if user.get("marital_status") != "single" else "独居 / 丧偶 / 离异"
    )
    st.session_state["comorbidity"] = int(user.get("comorbidity_count") or 2)
    st.session_state["self_health"] = int(user.get("self_rated_health") or 3)


def fill_high_risk_demo() -> None:
    messages = [
        {
            "role": "assistant",
            "text": INTERVIEW_GREETING,
        }
    ]
    for role, text in HIGH_RISK_DEMO:
        messages.append({"role": role, "text": text})
    st.session_state.messages = messages
    st.session_state.agent_cues = []
    st.session_state.safety_alert = False


def inject_auth_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                linear-gradient(135deg, #f8faf7 0%, #f1f5f2 52%, #e9f2ee 100%);
        }
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2.5rem;
            max-width: 1480px;
        }
        .auth-brand-card {
            position: relative;
            min-height: clamp(620px, 78vh, 720px);
            overflow: hidden;
            border: 0;
            border-radius: 0;
            padding: 2.2rem 2.9rem 2.2rem 0;
            color: #18282b;
            background: transparent;
            box-shadow: none;
        }
        .auth-brand-card::before {
            display: none;
        }
        .auth-brand-lockup {
            position: relative;
            z-index: 1;
            display: flex;
            align-items: center;
            gap: 0.9rem;
            margin-bottom: 2rem;
        }
        .auth-brand-mark {
            width: 48px;
            height: 48px;
            padding: 7px;
            border-radius: 9px;
            background: #e8f1ee;
            border: 1px solid #d0e1db;
            box-shadow: none;
        }
        .auth-brand-mark img {
            display: block;
            width: 100%;
            height: 100%;
        }
        .auth-brand-name {
            color: #18282b;
            font-size: 1.04rem;
            font-weight: 760;
            letter-spacing: 0;
        }
        .auth-brand-sub {
            margin-top: 0.12rem;
            color: #68797c;
            font-size: 0.78rem;
        }
        .auth-brand-card h1 {
            position: relative;
            z-index: 1;
            margin: 0;
            color: #18282b;
            font-family: "Songti SC", "STSong", "Noto Serif CJK SC", "Times New Roman", serif;
            font-size: clamp(2.35rem, 3vw, 3rem);
            font-weight: 700;
            line-height: 1.22;
            letter-spacing: 0;
        }
        .auth-brand-copy {
            position: relative;
            z-index: 1;
            max-width: 31rem;
            margin: 1rem 0 0;
            color: #66777b;
            font-size: 0.98rem;
            line-height: 1.7;
        }
        .auth-brand-illustration {
            position: relative;
            z-index: 1;
            margin-top: 1.55rem;
            padding: 0.5rem;
            overflow: hidden;
            border: 1px solid #d8e2de;
            border-radius: 12px;
            background:
                linear-gradient(145deg, rgba(255, 255, 255, 0.96), rgba(237, 247, 243, 0.88));
            box-shadow: 0 18px 38px rgba(34, 72, 78, 0.09);
        }
        .auth-brand-illustration img {
            display: block;
            width: 100%;
            height: auto;
            border-radius: 10px;
        }
        .auth-trust-row {
            position: relative;
            z-index: 1;
            display: flex;
            flex-wrap: wrap;
            gap: 1rem;
            margin-top: 1.2rem;
            padding-top: 0.9rem;
            border-top: 1px solid #dbe4e1;
        }
        .auth-trust-chip {
            padding: 0;
            border: 0;
            border-radius: 0;
            background: transparent;
            color: #66777b;
            font-size: 0.74rem;
            font-weight: 650;
        }
        .auth-trust-chip::before {
            content: "";
            display: inline-block;
            width: 5px;
            height: 5px;
            margin-right: 0.4rem;
            border-radius: 50%;
            background: #b8863c;
            vertical-align: 0.12em;
        }
        .st-key-auth_panel {
            min-height: clamp(620px, 78vh, 720px);
            padding: 1.8rem 2rem 1.6rem;
            border: 1px solid rgba(58, 111, 103, 0.14);
            border-radius: 14px;
            background:
                linear-gradient(145deg, rgba(255, 255, 255, 0.86), rgba(245, 250, 248, 0.70));
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.82),
                0 16px 38px rgba(34, 72, 78, 0.07);
            backdrop-filter: blur(18px) saturate(1.08);
            -webkit-backdrop-filter: blur(18px) saturate(1.08);
        }
        .auth-form-head {
            margin-bottom: 0.65rem;
        }
        .auth-eyebrow {
            color: #0f766e;
            font-size: 0.7rem;
            font-weight: 740;
            letter-spacing: 0.14em;
        }
        .auth-form-head h2 {
            margin: 0.38rem 0 0.3rem;
            color: #18343b;
            color: #18282b;
            font-family: "Songti SC", "STSong", "Noto Serif CJK SC", "Times New Roman", serif;
            font-size: 2.25rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .auth-form-head p {
            margin: 0;
            color: #667b82;
            line-height: 1.62;
        }
        .auth-rule {
            margin: 0.7rem 0 0.9rem;
            padding: 0 0 0 0.8rem;
            border: 0;
            border-left: 2px solid #d3a356;
            border-radius: 0;
            background: transparent;
            color: #5d7074;
            font-size: 0.82rem;
            line-height: 1.58;
        }
        [data-testid="stTabs"] [data-baseweb="tab-list"] {
            display: flex;
            justify-content: flex-start;
            gap: 1.2rem;
            padding: 0;
            border: 0;
            border-bottom: 1px solid #d9e2df;
            border-radius: 0;
            background: transparent;
            box-shadow: none;
        }
        [data-testid="stTabs"] button[data-baseweb="tab"] {
            flex: 0 0 auto;
            justify-content: center;
            min-width: 0;
            height: 2.6rem;
            padding: 0.35rem 0.15rem;
            border: 0;
            border-bottom: 2px solid transparent;
            border-radius: 0;
            color: #5f777d;
            background: transparent;
            font-weight: 680;
            transition: color 0.18s ease, border-color 0.18s ease;
        }
        [data-testid="stTabs"] button[data-baseweb="tab"]:hover {
            color: #0f6b63;
            background: transparent;
            border-bottom-color: #b9d2cb;
        }
        [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            color: #18282b;
            background: transparent;
            border: 0;
            border-bottom: 2px solid #0f6f66;
            box-shadow: none;
        }
        [data-testid="stTabs"] [data-baseweb="tab-highlight"],
        [data-testid="stTabs"] [data-baseweb="tab-border"] {
            display: none;
        }
        div[data-testid="stForm"] {
            border: 0;
            border-radius: 0;
            background: transparent;
            padding: 0.5rem 0 0;
            box-shadow: none;
        }
        div[data-baseweb="tab-list"] {
            justify-content: center;
            gap: 1.1rem;
        }
        div[data-baseweb="tab"] {
            font-weight: 650;
        }
        div[data-testid="stTextInput"] input {
            min-height: 2.7rem;
            border-radius: 10px;
            background: transparent;
            border: 0;
            transition: border-color 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
        }
        div[data-testid="stTextInput"] div[data-baseweb="input"] {
            border: 1px solid #cddeda;
            border-radius: 10px;
            background: #fbfdfc;
            box-shadow: inset 0 1px 2px rgba(24, 70, 73, 0.03);
            transition: border-color 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
        }
        div[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within {
            border-color: #0f766e;
            box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.11);
            background: #ffffff;
        }
        div[data-testid="stFormSubmitButton"] button {
            min-height: 2.75rem;
            border-radius: 10px;
            font-weight: 700;
            background: linear-gradient(135deg, #13857b 0%, #0f6f66 58%, #0a5d57 100%);
            border-color: #0f766e;
            color: #ffffff;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.12),
                0 6px 14px rgba(15, 111, 102, 0.16);
            transition: transform 0.15s ease, box-shadow 0.18s ease, filter 0.18s ease;
        }
        div[data-testid="stFormSubmitButton"] button:hover {
            color: #ffffff;
            border-color: #0a625c;
            filter: brightness(0.98);
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.10),
                0 8px 18px rgba(15, 111, 102, 0.20);
            transform: translateY(-1px);
        }
        div[data-testid="stFormSubmitButton"] button:active {
            transform: translateY(0) scale(0.99);
        }
        .auth-security-note {
            margin-top: 0.8rem;
            padding: 0.8rem 0 0;
            border-top: 1px solid #dbe4e1;
            border-left: 0;
            background: transparent;
            color: #68797c;
            font-size: 0.78rem;
            line-height: 1.55;
        }
        .auth-account {
            padding: .55rem .7rem;
            border-radius: 10px;
            background: #eef6f4;
            border: 1px solid #d7e7e3;
            color: #24474f;
            font-size: .88rem;
            margin: .35rem 0 .7rem;
        }
        .role-pill {
            display: inline-block;
            padding: .1rem .45rem;
            border-radius: 999px;
            background: #d9efe9;
            color: #17635e;
            font-size: .78rem;
            font-weight: 600;
        }

        /* Editorial split-screen account entry */
        .stApp {
            background: #e9eeeb;
        }
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 1.2rem;
        }
        .auth-brand-card {
            min-height: clamp(650px, 84vh, 780px);
            padding: 2.15rem 2.25rem;
            color: #f5fbf9;
            background: #143b3a;
            border-radius: 2px;
        }
        .auth-brand-mark {
            width: 46px;
            height: 46px;
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 3px;
            background: rgba(255, 255, 255, 0.08);
        }
        .auth-brand-name {
            color: #ffffff;
        }
        .auth-brand-sub {
            color: #a9c0bc;
        }
        .auth-stage-label {
            margin-top: 2.6rem;
            color: #91b6af;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.65rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
        }
        .auth-brand-card h1 {
            max-width: 36rem;
            margin-top: 0.65rem;
            color: #ffffff;
            font-size: clamp(2.25rem, 3.15vw, 3.4rem);
            line-height: 1.3;
        }
        .auth-brand-copy {
            max-width: 33rem;
            color: #b9cbc7;
            font-size: 0.92rem;
            line-height: 1.8;
        }
        .auth-evidence-board {
            margin-top: 1.75rem;
            border-top: 1px solid rgba(221, 236, 231, 0.18);
            border-bottom: 1px solid rgba(221, 236, 231, 0.18);
        }
        .auth-evidence-head,
        .auth-evidence-row {
            display: grid;
            grid-template-columns: 2.2rem minmax(0, 1fr) auto;
            gap: 0.8rem;
            align-items: center;
        }
        .auth-evidence-head {
            grid-template-columns: 1fr auto;
            padding: 0.72rem 0 0.55rem;
            color: #789d96;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.61rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
        }
        .auth-evidence-row {
            padding: 0.64rem 0;
            border-top: 1px solid rgba(221, 236, 231, 0.11);
        }
        .auth-evidence-row b {
            color: #d7a35d;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.66rem;
        }
        .auth-evidence-row span {
            color: #edf5f3;
            font-size: 0.84rem;
            font-weight: 650;
        }
        .auth-evidence-row small {
            color: #88aaa3;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.58rem;
            letter-spacing: 0.05em;
        }
        .auth-trust-row {
            gap: 1.15rem;
            padding-top: 1rem;
            border-top-color: rgba(221, 236, 231, 0.16);
        }
        .auth-trust-chip {
            color: #aac0bc;
        }
        .auth-trust-chip::before {
            background: #d7a35d;
        }
        .st-key-auth_panel {
            min-height: clamp(650px, 84vh, 780px);
            padding: 2.35rem 2.15rem 1.8rem;
            border: 1px solid #d1dbd7;
            border-radius: 2px;
            background: #ffffff;
            box-shadow: none;
            backdrop-filter: none;
            -webkit-backdrop-filter: none;
        }
        .auth-eyebrow {
            color: #567d77;
            font-family: "SFMono-Regular", "Menlo", monospace;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .auth-form-head h2 {
            color: #14272a;
            font-size: 2.45rem;
        }
        .auth-form-head p {
            color: #657679;
        }
        .auth-rule {
            border-left-color: #b98a43;
            color: #617276;
        }
        [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            color: #14272a;
            border-bottom-color: #173347;
        }
        div[data-testid="stTextInput"] div[data-baseweb="input"] {
            border-radius: 3px;
            background: #fbfcfb;
        }
        div[data-testid="stFormSubmitButton"] button {
            border-radius: 3px;
            background: #173347;
            border-color: #173347;
            color: #ffffff;
            box-shadow: none;
        }
        div[data-testid="stFormSubmitButton"] button:hover {
            background: #102736;
            border-color: #102736;
            color: #ffffff;
            box-shadow: none;
        }
        .auth-security-note {
            border-top-color: #d7dfdc;
            color: #68797c;
        }
        .auth-brand-card {
            display: grid;
            grid-template-rows: auto 1fr auto;
            gap: 1.35rem;
            min-height: clamp(620px, 74vh, 680px);
            height: clamp(620px, 74vh, 680px);
            padding: 1.9rem 1.8rem;
        }
        .auth-brand-lockup {
            margin-bottom: 0;
        }
        .auth-brand-message {
            align-self: center;
            padding: 0.5rem 0;
        }
        .auth-stage-label {
            margin-top: 0;
        }
        .auth-brand-card h1 {
            max-width: 25rem;
            margin: 0.55rem 0 0;
            font-size: clamp(2.15rem, 2.6vw, 2.85rem);
            line-height: 1.28;
        }
        .auth-brand-copy {
            max-width: 24rem;
            margin-top: 0.9rem;
            font-size: 0.94rem;
            line-height: 1.72;
        }
        .auth-trust-row {
            margin-top: 0;
        }
        .st-key-auth_panel {
            display: flex;
            flex-direction: column;
            min-height: clamp(620px, 74vh, 680px);
            height: clamp(620px, 74vh, 680px);
            padding: 2rem 2.15rem 1.7rem;
        }
        .auth-form-head h2 {
            font-size: 2.25rem;
        }
        .auth-form-head p {
            max-width: 32rem;
        }
        .auth-brand-card {
            display: block;
            max-width: 720px;
            min-height: 0;
            height: auto;
            margin: 0.4rem auto 0;
            padding: 1rem 1.55rem 0.85rem;
            border-radius: 8px 8px 0 0;
            background:
                linear-gradient(118deg, #143b3a 0%, #173f3d 62%, #1b4642 100%);
            box-shadow: 0 18px 48px rgba(20, 59, 58, 0.14);
        }
        .auth-brand-message {
            display: grid;
            grid-template-columns: minmax(0, 1fr) minmax(220px, 0.78fr);
            gap: 0.5rem 1.2rem;
            align-items: center;
            margin-top: 0.68rem;
            padding: 0 0 0 0.92rem;
            border-left: 2px solid rgba(215, 163, 93, 0.88);
        }
        .auth-brand-message h1 {
            max-width: none;
            margin: 0;
            font-size: clamp(1.45rem, 1.8vw, 1.72rem);
            line-height: 1.28;
        }
        .auth-brand-message .auth-brand-copy {
            max-width: none;
            margin: 0;
            font-size: 0.8rem;
            line-height: 1.6;
        }
        .auth-brand-card .auth-trust-row {
            margin-top: 0.72rem;
            padding-top: 0.58rem;
        }
        .st-key-auth_panel {
            max-width: 720px;
            min-height: 0;
            height: auto;
            margin: -0.5rem auto 0.6rem;
            padding: 0.9rem 1.55rem 0.85rem;
            border-radius: 0 0 8px 8px;
            border-top: 0;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.9),
                0 22px 58px rgba(24, 53, 55, 0.10);
        }
        .st-key-auth_panel .auth-form-head h2 {
            margin-top: 0.2rem;
            font-size: 1.85rem;
        }
        .st-key-auth_panel [data-testid="stVerticalBlock"] {
            gap: 0.42rem;
        }
        .st-key-auth_panel [data-testid="stForm"] {
            gap: 0.45rem;
        }
        .st-key-auth_panel [data-testid="stTabs"] {
            margin-top: -0.1rem;
        }
        .st-key-auth_panel .auth-rule {
            margin: 0.15rem 0 0.55rem;
        }
        .st-key-auth_panel .auth-security-note {
            margin-top: 0.55rem;
            padding-top: 0.62rem;
        }
        .st-key-auth_panel [data-testid="stAlert"] {
            min-height: 2.7rem;
            border: 1px solid #ddd2ba;
            border-radius: 3px;
            background: #faf7ef;
            color: #4f4637;
            box-shadow: none;
        }
        .st-key-auth_panel [data-testid="stAlert"] p {
            color: inherit;
            font-variant-numeric: tabular-nums;
        }
        .auth-brand-card {
            animation: auth-panel-in 380ms cubic-bezier(0.2, 0.8, 0.2, 1) both;
        }
        .st-key-auth_panel {
            animation: auth-panel-in 420ms cubic-bezier(0.2, 0.8, 0.2, 1) 55ms both;
        }
        @keyframes auth-panel-in {
            from {
                opacity: 0;
                transform: translateY(8px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        @media (max-width: 900px) {
            .block-container {
                padding-top: 1rem;
            }
            .auth-brand-card {
                min-height: auto;
                height: auto;
                padding: 1.45rem;
                margin: 0 auto;
                border-radius: 8px 8px 0 0;
            }
            .auth-brand-message {
                grid-template-columns: 1fr;
                margin-top: 1rem;
                padding-left: 0.82rem;
            }
            .auth-brand-message h1 {
                font-size: 1.65rem;
            }
            .auth-brand-card h1 {
                font-size: 1.85rem;
            }
            .auth-stage-label {
                margin-top: 1.6rem;
            }
            .auth-evidence-row {
                grid-template-columns: 1.8rem minmax(0, 1fr);
            }
            .auth-evidence-row small {
                display: none;
            }
            .st-key-auth_panel {
                min-height: auto;
                height: auto;
                margin: -0.65rem auto 1rem;
                padding: 1.3rem;
                border-radius: 0 0 8px 8px;
            }
            .st-key-auth_panel [data-testid="stHorizontalBlock"] {
                display: block !important;
            }
            .st-key-auth_panel
                [data-testid="stHorizontalBlock"]
                > [data-testid="stColumn"] {
                width: 100% !important;
                min-width: 100% !important;
                margin-bottom: 0.55rem;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            .auth-brand-card,
            .st-key-auth_panel {
                animation: none !important;
            }
            div[data-testid="stFormSubmitButton"] button,
            [data-testid="stTabs"] button[data-baseweb="tab"] {
                transition: none !important;
            }
            div[data-testid="stFormSubmitButton"] button:hover,
            div[data-testid="stFormSubmitButton"] button:active {
                transform: none !important;
            }
        }

        /* Compact split workspace for account entry */
        .stApp {
            background:
                linear-gradient(135deg, #edf2ef 0%, #e7eeeb 52%, #eef3f0 100%);
        }
        [data-testid="stHeader"],
        [data-testid="stToolbar"] {
            display: none !important;
        }
        .block-container {
            width: 100%;
            max-width: none;
            min-height: 100vh;
            padding: 0;
        }
        .block-container > div {
            gap: 0 !important;
        }
        div[data-testid="stHorizontalBlock"] {
            gap: 0;
        }
        .st-key-auth_panel [data-testid="stHorizontalBlock"] {
            gap: 0.68rem;
        }
        .auth-brand-card,
        .st-key-auth_panel {
            min-height: 100vh;
            opacity: 1;
            transform: none;
        }
        .auth-brand-card {
            position: relative;
            display: flex;
            flex-direction: column;
            width: 100%;
            max-width: none;
            min-height: 100vh;
            height: auto;
            margin: 0;
            padding:
                clamp(1.8rem, 4.5vh, 3.4rem)
                clamp(2rem, 5vw, 5rem)
                clamp(1.4rem, 3vh, 2.4rem);
            overflow: hidden;
            border: 0;
            border-right: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 0;
            color: #f8fffc;
            background:
                radial-gradient(circle at 16% 8%, rgba(61, 142, 126, 0.32), transparent 34%),
                linear-gradient(148deg, #123b3a 0%, #164742 56%, #1a554b 100%);
            box-shadow:
                inset -1px 0 0 rgba(255, 255, 255, 0.04),
                16px 0 38px rgba(21, 56, 57, 0.08);
            animation: auth-workspace-in 420ms cubic-bezier(0.2, 0.8, 0.2, 1) both;
        }
        .auth-brand-lockup {
            display: flex;
            align-items: center;
            gap: 0.78rem;
            margin: 0;
        }
        .auth-brand-mark {
            width: 46px;
            height: 46px;
            flex: 0 0 46px;
            padding: 6px;
            border: 1px solid rgba(255, 255, 255, 0.22);
            border-radius: 11px;
            background: rgba(255, 255, 255, 0.09);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.14);
        }
        .auth-brand-name {
            color: #ffffff;
            font-size: 0.98rem;
            font-weight: 760;
        }
        .auth-brand-sub {
            margin-top: 0.16rem;
            color: #abc7c1;
            font-size: 0.69rem;
            letter-spacing: 0.03em;
        }
        .auth-brand-message {
            display: block;
            margin-top: clamp(2rem, 7vh, 5rem);
            padding: 0;
            border: 0;
        }
        .auth-stage-label {
            margin: 0;
            color: #8fb9b1;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.64rem;
            font-weight: 740;
            letter-spacing: 0.15em;
        }
        .auth-brand-card h1,
        .auth-brand-message h1 {
            max-width: 12ch;
            margin: 0.62rem 0 0;
            color: #ffffff;
            font-family: "Songti SC", "STSong", "Noto Serif CJK SC", "Times New Roman", serif;
            font-size: clamp(2.45rem, 4.1vw, 4rem);
            font-weight: 700;
            line-height: 1.22;
        }
        .auth-brand-copy,
        .auth-brand-message .auth-brand-copy {
            max-width: 27rem;
            margin: 1rem 0 0;
            color: #b9d0cb;
            font-size: 0.96rem;
            line-height: 1.78;
        }
        .auth-stage-rail {
            display: grid;
            gap: 0;
            margin-top: auto;
            padding: 0;
            border: 0;
            border-top: 1px solid rgba(204, 231, 224, 0.18);
            border-radius: 0;
            background: transparent;
            box-shadow: none;
            backdrop-filter: none;
            -webkit-backdrop-filter: none;
        }
        .auth-stage-flow-label {
            padding: 0.78rem 0 0.42rem;
            color: #88afa8;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.6rem;
            font-weight: 720;
            letter-spacing: 0.12em;
        }
        .auth-stage-item {
            display: flex;
            align-items: center;
            min-width: 0;
            padding: 0.72rem 0;
            border: 0;
            border-bottom: 1px solid rgba(204, 231, 224, 0.12);
            border-radius: 0;
            color: #c9dcd7;
            background: transparent;
            transform: none;
            transition: none;
        }
        .auth-stage-item:last-child {
            border-bottom: 0;
        }
        .auth-stage-copy {
            display: grid;
            min-width: 0;
            line-height: 1.15;
        }
        .auth-stage-copy b {
            color: inherit;
            font-size: 0.88rem;
            font-weight: 720;
        }
        .auth-stage-copy b::before {
            content: "";
            display: inline-block;
            width: 5px;
            height: 5px;
            margin-right: 0.55rem;
            border-radius: 50%;
            background: #d4aa66;
            vertical-align: 0.12em;
        }
        .auth-stage-copy small {
            margin-top: 0.2rem;
            color: inherit;
            font-size: 0.66rem;
            opacity: 0.66;
        }
        .auth-brand-footer {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem 0.9rem;
            margin-top: clamp(1rem, 2.8vh, 2rem);
            padding-top: 0.88rem;
            border-top: 1px solid rgba(205, 230, 223, 0.16);
            color: #9fbdb7;
            font-size: 0.67rem;
            font-weight: 650;
        }
        .auth-brand-footer span::before {
            content: "";
            display: inline-block;
            width: 4px;
            height: 4px;
            margin-right: 0.38rem;
            border-radius: 50%;
            background: #d4aa66;
            vertical-align: 0.12em;
        }
        .st-key-auth_panel {
            display: flex;
            flex-direction: column;
            width: 100%;
            max-width: none;
            min-height: 100vh;
            margin: 0;
            padding:
                clamp(2.5rem, 8vh, 5.8rem)
                clamp(2.4rem, 6vw, 6rem)
                clamp(1.35rem, 3vh, 2.4rem);
            overflow: hidden;
            border: 0;
            border-radius: 0;
            background:
                linear-gradient(145deg, rgba(255, 255, 255, 0.98), rgba(249, 252, 250, 0.94));
            box-shadow:
                inset 1px 0 0 rgba(255, 255, 255, 0.94),
                -14px 0 34px rgba(34, 65, 67, 0.055);
            backdrop-filter: blur(18px) saturate(1.04);
            -webkit-backdrop-filter: blur(18px) saturate(1.04);
            animation: auth-workspace-in 440ms cubic-bezier(0.2, 0.8, 0.2, 1) 55ms both;
        }
        .st-key-auth_panel [data-testid="stVerticalBlock"] {
            gap: 0.68rem;
        }
        .auth-form-head {
            margin: 0;
        }
        .auth-eyebrow {
            color: #527970;
            font-family: "SFMono-Regular", "Menlo", monospace;
            font-size: 0.64rem;
            font-weight: 760;
            letter-spacing: 0.13em;
        }
        .st-key-auth_panel .auth-form-head h2 {
            margin: 0.34rem 0 0.26rem;
            color: #132b30;
            font-family: "Songti SC", "STSong", "Noto Serif CJK SC", "Times New Roman", serif;
            font-size: clamp(2.25rem, 3vw, 3rem);
            line-height: 1.2;
        }
        .auth-form-head p {
            margin: 0;
            color: #687b7d;
            font-size: 0.94rem;
            line-height: 1.65;
        }
        .st-key-auth_panel .auth-rule {
            margin: 0.82rem 0 1rem;
            padding: 0.64rem 0.78rem;
            border: 1px solid #dde6e2;
            border-left: 3px solid #c89b57;
            border-radius: 8px;
            color: #5e7172;
            background: #f7faf8;
            font-size: 0.8rem;
            line-height: 1.5;
        }
        .st-key-auth_panel [data-testid="stTabs"] {
            margin: 0.15rem 0 0;
        }
        .st-key-auth_panel [data-testid="stTabs"] [data-baseweb="tab-list"] {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 4px;
            width: 100%;
            padding: 5px;
            border: 1px solid #d7e1de;
            border-radius: 11px;
            background: #edf3f0;
            box-shadow: inset 0 1px 2px rgba(25, 59, 61, 0.05);
        }
        .st-key-auth_panel [data-testid="stTabs"] button[data-baseweb="tab"] {
            position: relative;
            display: flex;
            align-items: center;
            justify-content: center;
            min-width: 0;
            height: 2.8rem;
            padding: 0.28rem 0.45rem;
            overflow: hidden;
            border: 1px solid transparent;
            border-radius: 8px;
            color: #5c7273;
            background: transparent;
            box-shadow: none;
            transition:
                transform 210ms cubic-bezier(0.2, 0.8, 0.2, 1),
                color 170ms ease,
                border-color 170ms ease,
                background 170ms ease,
                box-shadow 210ms ease;
        }
        .st-key-auth_panel [data-testid="stTabs"] button[data-baseweb="tab"]::before {
            content: "";
            position: absolute;
            inset: 0;
            background: linear-gradient(
                112deg,
                transparent 16%,
                rgba(255, 255, 255, 0.72) 46%,
                transparent 72%
            );
            transform: translateX(-130%);
            transition: transform 520ms cubic-bezier(0.22, 1, 0.36, 1);
            pointer-events: none;
        }
        .st-key-auth_panel [data-testid="stTabs"] button[data-baseweb="tab"] p {
            position: relative;
            z-index: 1;
            color: inherit;
            font-size: 0.85rem;
            font-weight: 710;
        }
        .st-key-auth_panel [data-testid="stTabs"] button[data-baseweb="tab"]:hover {
            border-color: rgba(125, 154, 147, 0.54);
            color: #18393a;
            background: rgba(255, 255, 255, 0.88);
            transform: translateY(-1px);
            box-shadow: 0 7px 15px rgba(38, 68, 69, 0.08);
        }
        .st-key-auth_panel [data-testid="stTabs"] button[data-baseweb="tab"]:hover::before {
            transform: translateX(130%);
        }
        .st-key-auth_panel [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            border-color: rgba(255, 255, 255, 0.80);
            color: #ffffff;
            background:
                radial-gradient(circle at 16% 15%, rgba(255, 255, 255, 0.19), transparent 40%),
                linear-gradient(135deg, #0d7469 0%, #173f4d 100%);
            box-shadow:
                inset 0 0 0 1px rgba(255, 255, 255, 0.16),
                0 8px 18px rgba(18, 62, 66, 0.18);
            transform: translateY(-1px);
        }
        .st-key-auth_panel [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] p {
            color: #ffffff;
        }
        .st-key-auth_panel [data-testid="stTabs"] [data-baseweb="tab-highlight"],
        .st-key-auth_panel [data-testid="stTabs"] [data-baseweb="tab-border"] {
            display: none;
        }
        .st-key-auth_panel [data-testid="stTabPanel"] {
            padding-top: 0.7rem;
        }
        .st-key-auth_panel div[data-testid="stForm"] {
            gap: 0.68rem;
            padding: 0.4rem 0 0;
            border: 0;
            border-radius: 0;
            background: transparent;
            box-shadow: none;
        }
        .st-key-auth_panel [data-testid="stWidgetLabel"] p {
            color: #354f52;
            font-size: 0.79rem;
            font-weight: 690;
        }
        .st-key-auth_panel div[data-testid="stTextInput"] div[data-baseweb="input"],
        .st-key-auth_panel div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            min-height: 3.05rem;
            border: 1px solid #cbdad6;
            border-radius: 10px;
            background: #f9fcfa;
            box-shadow: inset 0 1px 2px rgba(22, 62, 63, 0.035);
            transition:
                transform 190ms cubic-bezier(0.2, 0.8, 0.2, 1),
                border-color 170ms ease,
                background 170ms ease,
                box-shadow 190ms ease;
        }
        .st-key-auth_panel div[data-testid="stTextInput"] div[data-baseweb="input"]:hover,
        .st-key-auth_panel div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover {
            border-color: #9fbbb4;
            background: #ffffff;
            transform: translateY(-1px);
            box-shadow:
                inset 0 1px 2px rgba(22, 62, 63, 0.025),
                0 6px 13px rgba(30, 67, 68, 0.07);
        }
        .st-key-auth_panel div[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within,
        .st-key-auth_panel div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {
            border-color: #0f766e;
            background: #ffffff;
            box-shadow:
                0 0 0 3px rgba(15, 118, 110, 0.12),
                0 7px 16px rgba(26, 69, 69, 0.08);
        }
        .st-key-auth_panel div[data-testid="stTextInput"] input {
            min-height: 2.95rem;
            border: 0;
            background: transparent;
            color: #183336;
        }
        .st-key-auth_panel div[data-testid="stTextInput"] div[data-baseweb="base-input"] > input:focus,
        .st-key-auth_panel div[data-testid="stTextInput"] div[data-baseweb="base-input"] > input:focus-visible {
            outline: none !important;
            box-shadow: none !important;
        }
        .st-key-auth_panel div[data-testid="stTextInput"] div[data-baseweb="base-input"] > button {
            align-self: center;
            width: 30px;
            height: 30px;
            flex: 0 0 30px;
            margin-right: 4px;
            padding: 0;
            border: 0;
            border-radius: 0;
            color: #6f8180;
            background: transparent;
            opacity: 0.52;
            box-shadow: none;
            transition:
                color 170ms ease,
                opacity 170ms ease,
                transform 170ms ease;
        }
        .st-key-auth_panel div[data-testid="stTextInput"] div[data-baseweb="base-input"] > button svg {
            width: 16px;
            height: 16px;
        }
        .st-key-auth_panel div[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within div[data-baseweb="base-input"] > button {
            opacity: 0.38;
            transform: none;
        }
        .st-key-auth_panel div[data-testid="stTextInput"] div[data-baseweb="base-input"] > button:hover {
            color: #234f4c;
            background: transparent;
            opacity: 0.82;
            transform: none;
        }
        .st-key-auth_panel div[data-testid="stTextInput"] div[data-baseweb="base-input"] > button:focus,
        .st-key-auth_panel div[data-testid="stTextInput"] div[data-baseweb="base-input"] > button:focus-visible {
            outline: none !important;
            border: 0 !important;
            background: transparent !important;
            box-shadow: none !important;
        }
        .auth-captcha-labels {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.68rem;
            margin: 0.72rem 0 0.38rem;
            color: #344e50;
            font-size: 0.86rem;
            font-weight: 720;
            line-height: 1.35;
        }
        .auth-captcha-question {
            display: flex;
            align-items: center;
            width: 100%;
            min-height: 3.55rem;
            height: auto;
            margin: 0;
            padding: 0.9rem 1rem;
            box-sizing: border-box;
            border: 1px solid #cbded9;
            border-left: 3px solid #c79a55;
            border-radius: 9px;
            color: #344e50;
            background: #f1f7f4;
            font-size: 0.98rem;
            font-weight: 700;
            line-height: 1.45;
            font-variant-numeric: tabular-nums;
            overflow: visible;
            overflow-wrap: anywhere;
        }
        .auth-captcha-register {
            display: grid;
            gap: 0.42rem;
            margin-top: 0.55rem;
        }
        .auth-captcha-register-label {
            color: #344e50;
            font-size: 0.86rem;
            font-weight: 720;
            line-height: 1.35;
        }
        .st-key-auth_panel [data-testid="stColumn"]:has(.auth-captcha-question),
        .st-key-auth_panel
            [data-testid="stColumn"]:has(.auth-captcha-question)
            > [data-testid="stVerticalBlock"],
        .st-key-auth_panel
            [data-testid="stColumn"]:has(.auth-captcha-question)
            [data-testid="stElementContainer"],
        .st-key-auth_panel
            [data-testid="stColumn"]:has(.auth-captcha-question)
            [data-testid="stMarkdown"] {
            min-height: 3.55rem !important;
            height: auto !important;
            overflow: visible !important;
        }
        .st-key-auth_panel
            [data-testid="stHorizontalBlock"]:has(.auth-captcha-question)
            [data-testid="stTextInputRootElement"],
        .st-key-auth_panel
            [data-testid="stHorizontalBlock"]:has(.auth-captcha-question)
            div[data-baseweb="input"] {
            min-height: 3.55rem !important;
            height: auto !important;
        }
        .st-key-auth_panel
            [data-testid="stHorizontalBlock"]:has(.auth-captcha-question)
            input {
            min-height: 3.45rem !important;
        }
        .st-key-auth_panel [data-testid="InputInstructions"] {
            display: none !important;
        }
        .st-key-auth_panel [data-testid="stAlert"] {
            display: flex;
            align-items: center;
            min-height: 3.05rem;
            border: 1px solid #cbded9;
            border-left: 3px solid #c79a55;
            border-radius: 9px;
            background: #f1f7f4;
            color: #344e50;
            box-shadow: none;
        }
        .st-key-auth_panel [data-testid="stAlert"] p {
            color: inherit;
            font-size: 0.79rem;
            font-variant-numeric: tabular-nums;
        }
        .st-key-auth_panel [data-testid="stAlert"] svg {
            color: #8c6c34;
        }
        .st-key-auth_panel div[data-testid="stFormSubmitButton"] button,
        .st-key-auth_panel .stButton > button {
            position: relative;
            min-height: 3.05rem;
            overflow: hidden;
            border-radius: 9px;
            font-weight: 720;
            transition:
                transform 200ms cubic-bezier(0.2, 0.8, 0.2, 1),
                border-color 170ms ease,
                background 170ms ease,
                box-shadow 200ms ease,
                filter 170ms ease;
        }
        .st-key-auth_panel div[data-testid="stFormSubmitButton"] button::before,
        .st-key-auth_panel .stButton > button::before {
            content: "";
            position: absolute;
            inset: -30% auto -30% -32%;
            width: 24%;
            background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.44), transparent);
            transform: skewX(-18deg);
            transition: left 520ms cubic-bezier(0.22, 1, 0.36, 1);
            pointer-events: none;
        }
        .st-key-auth_panel div[data-testid="stFormSubmitButton"] button:hover::before,
        .st-key-auth_panel .stButton > button:hover::before {
            left: 116%;
        }
        .st-key-auth_panel div[data-testid="stFormSubmitButton"] button p,
        .st-key-auth_panel .stButton > button p {
            position: relative;
            z-index: 1;
        }
        .st-key-auth_panel div[data-testid="stFormSubmitButton"] button {
            border: 1px solid rgba(255, 255, 255, 0.72);
            color: #ffffff;
            background:
                radial-gradient(circle at 15% 15%, rgba(255, 255, 255, 0.18), transparent 40%),
                linear-gradient(135deg, #0e766a 0%, #173f4d 100%);
            box-shadow:
                inset 0 0 0 1px rgba(255, 255, 255, 0.13),
                0 9px 19px rgba(18, 72, 71, 0.18);
        }
        .st-key-auth_panel div[data-testid="stFormSubmitButton"] button:hover {
            color: #ffffff;
            border-color: rgba(255, 255, 255, 0.90);
            background:
                radial-gradient(circle at 15% 15%, rgba(255, 255, 255, 0.22), transparent 42%),
                linear-gradient(135deg, #0c6e63 0%, #133944 100%);
            transform: translateY(-2px) scale(1.006);
            box-shadow:
                inset 0 0 0 1px rgba(255, 255, 255, 0.18),
                0 13px 25px rgba(18, 72, 71, 0.24);
            filter: none;
        }
        .st-key-auth_panel div[data-testid="stFormSubmitButton"] button:active {
            transform: translateY(0) scale(0.99);
            box-shadow:
                inset 0 0 0 1px rgba(255, 255, 255, 0.12),
                0 5px 12px rgba(18, 72, 71, 0.18);
        }
        .st-key-auth_panel .stButton > button {
            border: 1px solid #bfd3ce;
            color: #244e4c;
            background: #f4f9f7;
            box-shadow: 0 5px 13px rgba(35, 72, 70, 0.06);
        }
        .st-key-auth_panel .stButton > button:hover {
            border-color: #95b5ac;
            color: #173f3d;
            background: #ffffff;
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(35, 72, 70, 0.10);
        }
        .auth-access-board {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            margin-top: auto;
            overflow: hidden;
            border: 1px solid #dce6e2;
            border-radius: 10px;
            background: #f6faf8;
        }
        .auth-access-item {
            min-width: 0;
            padding: 0.86rem 0.95rem;
        }
        .auth-access-item + .auth-access-item {
            border-left: 1px solid #dce6e2;
        }
        .auth-access-item span,
        .auth-access-item strong {
            display: block;
        }
        .auth-access-item span {
            color: #7a8b8c;
            font-size: 0.68rem;
            font-weight: 650;
        }
        .auth-access-item strong {
            margin-top: 0.18rem;
            color: #27494b;
            font-size: 0.83rem;
            font-weight: 730;
        }
        .st-key-auth_panel .auth-security-note {
            margin: 0.7rem 0 0;
            padding: 0.72rem 0 0;
            border: 0;
            border-top: 1px solid #dce5e2;
            border-radius: 0;
            color: #728183;
            background: transparent;
            font-size: 0.75rem;
            line-height: 1.52;
        }
        .st-key-auth_panel > [data-testid="stElementContainer"]:last-child {
            margin-top: auto;
        }
        .st-key-auth_panel button:focus-visible,
        .st-key-auth_panel input:focus-visible,
        .st-key-auth_panel [role="tab"]:focus-visible {
            outline: 2px solid #0f766e !important;
            outline-offset: 2px !important;
        }
        @keyframes auth-workspace-in {
            from {
                opacity: 0;
                transform: translateY(10px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        @media (max-width: 900px) {
            .block-container {
                min-height: 100vh;
                padding: 0;
            }
            div[data-testid="stHorizontalBlock"] {
                display: flex !important;
                flex-direction: column !important;
                gap: 0 !important;
            }
            div[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                width: 100% !important;
                min-width: 100% !important;
                flex: 1 1 100% !important;
            }
            .auth-brand-card,
            .st-key-auth_panel {
                min-height: auto;
                height: auto;
                border-radius: 0;
            }
            .auth-brand-card {
                padding: 1.4rem;
                border-right: 0;
                border-bottom: 1px solid rgba(255, 255, 255, 0.12);
            }
            .auth-brand-message {
                margin-top: 1.25rem;
            }
            .auth-brand-card h1,
            .auth-brand-message h1 {
                max-width: none;
                font-size: clamp(2rem, 8vw, 2.7rem);
            }
            .auth-stage-rail {
                margin-top: 1.15rem;
            }
            .auth-stage-item {
                padding: 0.64rem 0;
            }
            .auth-stage-copy {
                line-height: 1.2;
            }
            .auth-stage-copy b {
                font-size: 0.8rem;
            }
            .st-key-auth_panel {
                min-height: auto;
                padding: 1.4rem;
            }
            .auth-access-board {
                margin-top: 1.2rem;
            }
            .st-key-auth_panel
                div[data-testid="stHorizontalBlock"]:has(.auth-captcha-question) {
                display: flex !important;
                flex-direction: row !important;
                gap: 0.68rem !important;
            }
            .st-key-auth_panel
                div[data-testid="stHorizontalBlock"]:has(.auth-captcha-question)
                > [data-testid="stColumn"] {
                width: auto !important;
                min-width: 0 !important;
                flex: 1 1 0 !important;
            }
        }
        @media (max-width: 560px) {
            .auth-brand-lockup {
                gap: 0.62rem;
            }
            .auth-brand-mark {
                width: 40px;
                height: 40px;
                flex-basis: 40px;
            }
            .auth-stage-rail {
                display: none;
            }
            .auth-brand-footer {
                margin-top: 0.9rem;
            }
            .st-key-auth_panel {
                padding: 1.1rem;
            }
            .st-key-auth_panel [data-testid="stTabs"] button[data-baseweb="tab"] {
                height: 2.35rem;
                padding-inline: 0.3rem;
            }
            .st-key-auth_panel [data-testid="stTabs"] button[data-baseweb="tab"] p {
                font-size: 0.78rem;
            }
            .auth-captcha-labels,
            .st-key-auth_panel
                div[data-testid="stHorizontalBlock"]:has(.auth-captcha-question) {
                gap: 0.55rem !important;
            }
            .auth-access-item {
                padding: 0.72rem 0.55rem;
            }
            .auth-access-item strong {
                font-size: 0.76rem;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            .auth-brand-card,
            .st-key-auth_panel {
                animation: none !important;
            }
            .st-key-auth_panel [data-testid="stTabs"] button[data-baseweb="tab"],
            .st-key-auth_panel [data-testid="stTabs"] button[data-baseweb="tab"]::before,
            .st-key-auth_panel div[data-testid="stTextInput"] div[data-baseweb="input"],
            .st-key-auth_panel div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
            .st-key-auth_panel div[data-testid="stFormSubmitButton"] button,
            .st-key-auth_panel .stButton > button {
                transition: none !important;
            }
            .st-key-auth_panel [data-testid="stTabs"] button[data-baseweb="tab"]:hover,
            .st-key-auth_panel div[data-testid="stTextInput"] div[data-baseweb="input"]:hover,
            .st-key-auth_panel div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
            .st-key-auth_panel div[data-testid="stFormSubmitButton"] button:hover,
            .st-key-auth_panel div[data-testid="stFormSubmitButton"] button:active,
            .st-key-auth_panel .stButton > button:hover {
                transform: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _auth_challenge(key: str) -> dict | None:
    challenge = st.session_state.get(key)
    if not isinstance(challenge, dict) or not challenge.get("challenge_id"):
        challenge = backend.auth_challenge()
        if challenge:
            st.session_state[key] = challenge
    return challenge if isinstance(challenge, dict) else None


def _clear_auth_state() -> None:
    backend.set_auth_token(None)
    for key in list(st.session_state.keys()):
        st.session_state.pop(key, None)


def _finish_login(result: dict) -> None:
    backend.set_auth_token(result.get("token"))
    account = result.get("account") or {}
    st.session_state.auth_token = result.get("token")
    st.session_state.auth_account = account
    st.session_state.login_welcome = (
        account.get("display_name") or account.get("username") or ""
    )
    for key in ["login_challenge", "register_challenge", "auth_flash"]:
        st.session_state.pop(key, None)


def ensure_auth_session() -> bool:
    token = st.session_state.get("auth_token")
    if not token:
        return False
    backend.set_auth_token(str(token))
    account = backend.auth_me()
    if account:
        st.session_state.auth_account = account
        return True
    _clear_auth_state()
    return False


def render_auth_gate() -> None:
    inject_auth_css()
    shell = st.columns([1])[0]
    with shell:
        logo_path = PROJECT_ROOT / "webapp" / "assets" / "logo-mark.svg"
        logo_uri = ""
        if logo_path.exists():
            logo_uri = (
                "data:image/svg+xml;base64,"
                + base64.b64encode(logo_path.read_bytes()).decode("ascii")
            )
        brand_col, form_col = st.columns(
            [0.82, 1.18],
            gap="small",
            vertical_alignment="top",
        )
        with brand_col:
            st.markdown(
                f"""
                <section class="auth-brand-card" aria-label="研究工作台说明">
                    <div class="auth-brand-lockup">
                        <div class="auth-brand-mark"><img src="{logo_uri}" alt=""></div>
                        <div>
                            <div class="auth-brand-name">老年抑郁风险筛查</div>
                            <div class="auth-brand-sub">Clinical research screening</div>
                        </div>
                    </div>
                    <div class="auth-brand-message">
                        <div class="auth-stage-label">研究工作台</div>
                        <h1>先完成评估<br>再开始对话</h1>
                        <p class="auth-brand-copy">
                            量表与背景信息会延续到后续对话和风险复核中。
                        </p>
                    </div>
                    <div class="auth-stage-rail" aria-label="工作流程">
                        <div class="auth-stage-flow-label">评估流程</div>
                        <div class="auth-stage-item">
                            <span class="auth-stage-copy">
                                <b>基线评估</b>
                                <small>背景信息与量表</small>
                            </span>
                        </div>
                        <div class="auth-stage-item">
                            <span class="auth-stage-copy">
                                <b>情境对话</b>
                                <small>延续评估上下文</small>
                            </span>
                        </div>
                        <div class="auth-stage-item">
                            <span class="auth-stage-copy">
                                <b>风险复核</b>
                                <small>线索与结果归档</small>
                            </span>
                        </div>
                    </div>
                    <div class="auth-brand-footer">
                        <span>本地优先</span>
                        <span>科研辅助</span>
                        <span>结果可解释</span>
                    </div>
                </section>
                """,
                unsafe_allow_html=True,
            )
        with form_col:
            auth_panel = st.container(key="auth_panel")
            auth_panel.markdown(
                """
                <div class="auth-form-head">
                    <div class="auth-eyebrow">账号入口</div>
                    <h2>进入研究工作台</h2>
                    <p>登录后继续评估、对话与结果查看。</p>
                </div>
                <div class="auth-rule">
                    密码至少 8 位，并同时包含大写和小写字母。
                </div>
                """,
                unsafe_allow_html=True,
            )
            flash = st.session_state.pop("auth_flash", None)
            if flash:
                auth_panel.error(flash)
            login_tab, register_tab, recovery_tab = auth_panel.tabs(
                ["登录", "注册", "找回密码"]
            )

            with login_tab:
                with st.form("auth_login_form"):
                    username = st.text_input("用户名", key="login_username")
                    password = st.text_input("密码", type="password", key="login_password")
                    challenge = _auth_challenge("login_challenge")
                    st.markdown(
                        """
                        <div class="auth-captcha-labels">
                            <span>人机验证</span>
                            <span>计算结果</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    challenge_col, answer_col = st.columns([1, 1])
                    with challenge_col:
                        if challenge:
                            st.markdown(
                                f"""
                                <div class="auth-captcha-question">
                                    {html.escape(str(challenge["question"]))}
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                        else:
                            st.error("无法连接后端获取人机验证，请确认桌面版后端已启动。")
                    with answer_col:
                        answer = st.text_input(
                            "计算结果",
                            key="login_answer",
                            placeholder="填写计算结果",
                            label_visibility="collapsed",
                        )
                    submitted = st.form_submit_button(
                        "登录",
                        width="stretch",
                        type="primary",
                    )
                if submitted:
                    if challenge is None:
                        st.session_state.auth_flash = "无法获取人机验证，请稍后重试"
                    else:
                        result = backend.auth_login(
                            username.strip(),
                            password,
                            challenge["challenge_id"],
                            answer.strip(),
                        )
                        if result.get("ok"):
                            _finish_login(result)
                            st.rerun()
                        st.session_state.auth_flash = result.get("error") or "登录失败"
                        st.session_state.pop("login_challenge", None)
                        st.rerun()

            with register_tab:
                question_options = backend.auth_security_options() or [
                    "您最喜欢的颜色是？",
                    "您小时候居住的城市是？",
                    "您最喜欢的一道菜是？",
                    "您第一只宠物的名字是？",
                ]
                with st.form("auth_register_form"):
                    reg_username = st.text_input("用户名", key="register_username")
                    display_name = st.text_input("显示名称（可选）", key="register_display_name")
                    reg_password = st.text_input(
                        "密码", type="password", key="register_password"
                    )
                    confirm_password = st.text_input(
                        "确认密码", type="password", key="register_confirm_password"
                    )
                    reg_challenge = _auth_challenge("register_challenge")
                    if reg_challenge:
                        st.markdown(
                            f"""
                            <div class="auth-captcha-register">
                                <div class="auth-captcha-register-label">人机验证</div>
                                <div class="auth-captcha-question">
                                    {html.escape(str(reg_challenge["question"]))}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.error("无法连接后端获取人机验证，请确认桌面版后端已启动。")
                    reg_answer = st.text_input(
                        "计算结果",
                        key="register_answer",
                        placeholder="填写计算结果",
                    )
                    st.markdown("**密保问题**")
                    security_questions = []
                    security_answers = []
                    for index in range(3):
                        q_col, a_col = st.columns([1.25, 1])
                        with q_col:
                            question = st.selectbox(
                                f"问题 {index + 1}",
                                question_options,
                                index=min(index, len(question_options) - 1),
                                key=f"register_security_question_{index}",
                            )
                        with a_col:
                            answer = st.text_input(
                                f"答案 {index + 1}",
                                key=f"register_security_answer_{index}",
                            )
                        security_questions.append(question)
                        security_answers.append(answer)
                    register_submitted = st.form_submit_button(
                        "注册并登录",
                        width="stretch",
                        type="primary",
                    )
                if register_submitted:
                    if reg_challenge is None:
                        st.session_state.auth_flash = "无法获取人机验证，请稍后重试"
                    elif reg_password != confirm_password:
                        st.session_state.auth_flash = "两次输入的密码不一致"
                    elif len(set(security_questions)) != 3:
                        st.session_state.auth_flash = "三个密保问题不能重复"
                    else:
                        result = backend.auth_register(
                            reg_username.strip(),
                            reg_password,
                            display_name.strip(),
                            reg_challenge["challenge_id"],
                            reg_answer.strip(),
                            security_questions,
                            security_answers,
                        )
                        if result.get("ok"):
                            _finish_login(result)
                            st.rerun()
                        st.session_state.auth_flash = result.get("error") or "注册失败"
                    st.session_state.pop("register_challenge", None)
                    st.rerun()

            with recovery_tab:
                st.caption("先填写完整用户名并获取密保问题，再回答全部问题并设置新密码。")
                recovery_username = st.text_input(
                    "用户名", key="recovery_username_input"
                )
                if st.button("获取密保问题", width="stretch", key="recovery_questions_button"):
                    result = backend.auth_recovery_questions(recovery_username.strip())
                    if result.get("ok"):
                        st.session_state.recovery_username = recovery_username.strip()
                        st.session_state.recovery_questions = result.get("questions") or []
                        st.session_state.auth_flash = "密保问题已加载，请完整作答"
                    else:
                        st.session_state.auth_flash = result.get("error") or "无法获取密保问题"
                        st.session_state.pop("recovery_questions", None)
                    st.rerun()

                recovery_questions = st.session_state.get("recovery_questions") or []
                if recovery_questions:
                    with st.form("auth_recovery_form"):
                        recovery_answers = []
                        for index, question in enumerate(recovery_questions):
                            st.markdown(f"**{index + 1}. {question}**")
                            recovery_answers.append(
                                st.text_input(
                                    f"答案 {index + 1}",
                                    key=f"recovery_answer_{index}",
                                )
                            )
                        new_password = st.text_input(
                            "新密码", type="password", key="recovery_new_password"
                        )
                        confirm_new_password = st.text_input(
                            "确认新密码",
                            type="password",
                            key="recovery_confirm_password",
                        )
                        reset_submitted = st.form_submit_button(
                            "重置密码",
                            width="stretch",
                            type="primary",
                        )
                    if reset_submitted:
                        if new_password != confirm_new_password:
                            st.session_state.auth_flash = "两次输入的新密码不一致"
                        else:
                            result = backend.auth_recovery_reset(
                                st.session_state.get("recovery_username", ""),
                                recovery_answers,
                                new_password,
                            )
                            if result.get("ok"):
                                st.session_state.auth_flash = "密码已重置，请返回登录"
                                st.session_state.pop("recovery_questions", None)
                                st.session_state.pop("recovery_username", None)
                            else:
                                st.session_state.auth_flash = result.get("error") or "密码重置失败"
                        st.rerun()

            auth_panel.markdown(
                """
                <div class="auth-access-board" aria-label="数据处理说明">
                    <div class="auth-access-item">
                        <span>数据存储</span>
                        <strong>默认本地</strong>
                    </div>
                    <div class="auth-access-item">
                        <span>第三方模型</span>
                        <strong>先征得同意</strong>
                    </div>
                    <div class="auth-access-item">
                        <span>使用边界</span>
                        <strong>科研辅助</strong>
                    </div>
                </div>
                <div class="auth-security-note">
                    仅用于科研风险筛查，不替代医生诊断；第三方模型调用前会完成脱敏确认。
                </div>
                """,
                unsafe_allow_html=True,
            )


def risk_gauge(probability: float) -> go.Figure:
    value = round(probability * 100, 1)
    color = "#16a34a" if value < 40 else "#f59e0b" if value < 70 else "#dc2626"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": "%", "font": {"size": 30, "color": color}},
            title={"text": "抑郁风险概率", "font": {"size": 13}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color, "thickness": 0.24},
                "steps": [
                    {"range": [0, 40], "color": "#e7f6ec"},
                    {"range": [40, 70], "color": "#fdf0d8"},
                    {"range": [70, 100], "color": "#fde5e5"},
                ],
                "threshold": {"line": {"color": color, "width": 3}, "thickness": 0.8, "value": value},
            },
        )
    )
    fig.update_layout(
        height=215,
        margin=dict(l=12, r=12, t=28, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def assessment_report_markdown(
    user: dict | None,
    demographics: dict,
    result: dict,
    scale_name: str,
    transcript: list[dict],
    safety_alert: bool,
) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    level_cn = {"low": "低风险", "medium": "中风险", "high": "高风险"}.get(
        result.get("risk_level"), "未知"
    )
    scale_level_cn = SCALE_LEVEL_LABELS.get(
        result.get("scale_level"), result.get("scale_level", "")
    )
    lines = [
        "# 老年抑郁风险筛查报告",
        "",
        f"生成时间：{now}",
        "",
        "## 用户信息",
        "",
    ]
    if user:
        gender = "女" if user.get("gender") == "female" else "男"
        lines += [
            f"- 姓名 / 编号：{user.get('name', '-')}",
            f"- 年龄：{user.get('age', '-')} 岁",
            f"- 性别：{gender}",
            f"- 慢性病数量：{user.get('comorbidity_count', '-')} 项",
        ]
    else:
        lines.append("- 未选择用户档案")
    lines += [
        "",
        "## 本次评估输入",
        "",
        f"- 量表：{SCALE_LABELS.get(scale_name, scale_name)}",
        f"- 年龄：{demographics.get('age', '-')} 岁",
        f"- 性别：{'女' if demographics.get('gender') == 'female' else '男'}",
        f"- 婚姻状况：{'有伴侣' if demographics.get('married') else '独居 / 丧偶 / 离异'}",
        f"- 慢性病数量：{demographics.get('comorbidity_count', '-')} 项",
        f"- 睡眠质量：{demographics.get('sleep_quality', '-')}（1 很好 → 4 较差）",
        f"- 自评健康：{demographics.get('self_rated_health', '-')}（1 很好 → 5 很差）",
        "",
        "## 评估结果",
        "",
        f"- 抑郁风险概率：**{float(result.get('depression_probability') or 0):.0%}**",
        f"- 风险等级：**{level_cn}**",
        f"- 量表分：{result.get('scale_score', '-')}（等级：{scale_level_cn}）",
        "",
        "### 风险构成",
        "",
        "| 信号 | 风险 |",
        "| --- | ---: |",
        f"| 语言风险 | {float(result.get('text_risk', 0)):.0%} |",
        f"| 量表风险 | {float(result.get('scale_risk', 0)):.0%} |",
        f"| 背景 / 共病 | {float(result.get('context_risk', 0)):.0%} |",
    ]
    if result.get("text_risk_note"):
        lines.append(f"| 语言说明 | {result['text_risk_note']} |")
    if result.get("expression_risk") is not None:
        lines.append(f"| 表情 / 行为 | {float(result['expression_risk']):.0%} |")
    if result.get("mpdd_risk") is not None:
        lines.append(f"| MPDD 多模态 | {float(result['mpdd_risk']):.0%} |")
    fusion_cn = "已学习融合权重" if result.get("fusion_mode") == "learned" else "文献先验权重"
    lines += [
        "",
        f"融合方式：{fusion_cn}",
        "",
    ]
    language_cues = result.get("language_cues") or []
    if language_cues:
        cue_text = "、".join(
            f"{c['cue']}（{c['confidence']:.0%}）" if isinstance(c, dict) else str(c)
            for c in language_cues
        )
        lines += ["### 语言线索", "", cue_text, ""]
    if result.get("llm_summary"):
        lines += ["### 大模型摘要", "", str(result["llm_summary"]), ""]
    if transcript:
        lines += ["### 对话记录", ""]
        for msg in transcript:
            role = "用户" if msg.get("role") == "user" else "系统"
            lines.append(f"> {role}：{msg.get('text', '')}")
        lines.append("")
    if safety_alert or result.get("risk_level") == "high":
        lines += [
            "### 安全提示",
            "",
            "本次筛查出现高风险或安全相关表达，请优先联系家人或医生。",
            "全国心理援助热线：12356；紧急情况请拨打 120 / 110。",
            "",
        ]
    lines += [
        "---",
        "",
        "本报告仅用于科研筛查与风险提示，不替代临床诊断。",
        "",
    ]
    return "\n".join(lines)


def conversation_export_markdown(
    messages: list[dict],
    mode: str,
    cues: list,
    safety_alert: bool,
    memory: dict | None = None,
    guidance_titles: list | None = None,
    accepted_actions: list | None = None,
    safety_plan_status: str = "",
    clinical_summary: str = "",
    support_preference: str = "",
    general_medical_title: str = "",
    medical_sources: list | None = None,
) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    mode_cn = "温情问询" if mode == "interview" else "日常陪伴式聊天"
    lines = [
        "# 对话记录",
        "",
        f"模式：{mode_cn}",
        f"导出时间：{now}",
        "",
    ]
    for msg in messages:
        role = "用户" if msg.get("role") == "user" else "系统"
        lines.append(f"> {role}：{msg.get('text', '')}")
    if cues:
        lines += ["", "## 风险线索", ""]
        lines.append("、".join(str(c) for c in cues))
    if memory:
        lines += ["", "## 对话记忆", ""]
        for key, value in memory.items():
            lines.append(f"- {key}：{value}")
    if guidance_titles:
        lines += ["", "## 本轮支持策略", ""]
        lines.append("、".join(str(item) for item in guidance_titles))
    if accepted_actions:
        lines += ["", "## 已确认行动", ""]
        for action in accepted_actions:
            lines.append(f"- {action}")
    if clinical_summary:
        lines += ["", "## 临床访谈摘要", "", clinical_summary]
    if support_preference:
        preference_label = {
            "listen": "先倾听",
            "action": "一起想办法",
            "both": "倾听并一起想办法",
        }.get(support_preference, support_preference)
        lines += ["", "## 支持偏好", "", preference_label]
    if general_medical_title:
        lines += ["", "## 医学知识线索", "", general_medical_title]
    if medical_sources:
        lines += ["", "## MedlinePlus 参考", ""]
        for source in medical_sources:
            title = source.get("title_zh") or source.get("title") or "医学科普"
            url = source.get("url") or ""
            lines.append(f"- [{title}]({url})" if url else f"- {title}")
    if safety_alert:
        lines += [
            "",
            "## 安全事件",
            "",
            "对话中出现需要关注的安全表达。请优先联系家人或医生；",
            "全国心理援助热线 12356，紧急情况请拨打 120 / 110。",
        ]
    safety_labels = {
        "checking": "正在确认当前安全与可联系的人",
        "support_confirmed": "已确认有人陪伴，建议今天继续联系专业人员",
        "emergency_referral": "已进入紧急求助提示，请立即联系真人帮助",
    }
    if safety_plan_status:
        lines += [
            "",
            "## 安全计划",
            "",
            safety_labels.get(safety_plan_status, safety_plan_status),
        ]
    lines += ["", "---", "", "本记录仅用于科研筛查与风险提示，不替代临床诊断。"]
    return "\n".join(lines)


def persist_assessment(active_user: dict, record: dict, signature: str) -> bool:
    if not st.session_state.get("assessment_storage_consent", False):
        return False
    if signature == st.session_state.get("last_saved_signature"):
        return False
    backend.save_assessment(active_user["id"], record)
    st.session_state.last_saved_signature = signature
    return True


def status_pill(ok: bool, ok_text: str, wait_text: str) -> str:
    cls = "status-ok" if ok else "status-wait"
    label = ok_text if ok else wait_text
    return f'<span class="status-pill {cls}">{label}</span>'


def dialogue_engine_caption(
    engine: str,
    reason: str,
    latency_ms,
    prompt_version: str = "",
) -> str:
    labels = {
        "llm": "大模型增强",
        "fastpath": "预案快速响应",
        "cache": "缓存复用",
        "local": "本地规则",
    }
    reason_labels = {
        "safety_rule": "安全规则",
        "response_cache": "缓存命中",
        "intent_model": "意图模型",
        "llm": "云端模型",
        "llm_fallback": "云端失败回退",
        "keyword_or_rule": "关键词规则",
        "local_fallback": "本地回退",
        "greeting": "问候预案",
        "slot_followup": "澄清与跟进",
        "clinical_red_flag": "临床安全分流",
        "medical_boundary": "医学边界保护",
        "help_request": "主动求助分流",
    }
    text = f"对话引擎：{labels.get(engine, engine or '本地规则')}"
    if reason and reason in reason_labels:
        text += f" · {reason_labels[reason]}"
    if prompt_version:
        text += f" · Prompt {prompt_version}"
    try:
        latency = float(latency_ms or 0)
        if latency > 0:
            text += f" · {latency:.0f} ms"
    except (TypeError, ValueError):
        pass
    return text


def human_bytes(size: int) -> str:
    value = float(size or 0)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def render_sidebar(
    nav_groups: list[tuple[str, list[str]]] | None = None,
    selected_nav: str = "",
) -> str:
    account = st.session_state.get("auth_account") or {}
    is_admin = account.get("role") == "admin"
    with st.sidebar:
        logo_path = PROJECT_ROOT / "webapp" / "assets" / "logo-mark.svg"
        logo_uri = ""
        if logo_path.exists():
            logo_uri = (
                "data:image/svg+xml;base64,"
                + base64.b64encode(logo_path.read_bytes()).decode("ascii")
            )
        st.markdown(
            f"""
            <div class="sidebar-brand">
                <div class="sidebar-brand-mark"><img src="{logo_uri}" alt=""></div>
                <div>
                    <div class="sidebar-brand-kicker">科研风险筛查</div>
                    <div class="sidebar-brand-name">老年抑郁风险筛查</div>
                    <div class="sidebar-brand-sub">多模态评估工作台</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        role_text = "管理员" if is_admin else "普通用户"
        status = st.session_state.get("_system_status") or {}
        status_rows = [
            status.get("charls_ready"),
            status.get("mpdd_ready"),
            status.get("cmdc_ready"),
            status.get("incremental_validation_ready"),
            status.get("medical_kb_ready"),
        ]
        ready_count = sum(bool(value) for value in status_rows)
        st.markdown(
            f'<div class="sidebar-account">'
            f'<div class="sidebar-account-top">'
            f'<div class="sidebar-account-label">当前账号 · {role_text}</div>'
            f'<span class="sidebar-ready"><i></i>核心 {ready_count}/{len(status_rows)}</span>'
            f"</div>"
            f'<div class="sidebar-account-name">'
            f'{account.get("display_name") or account.get("username")}'
            f'<span class="sidebar-account-handle">@{account.get("username", "")}</span>'
            f"</div></div>",
            unsafe_allow_html=True,
        )
        if nav_groups:
            st.markdown(
                '<div class="sidebar-nav-heading">功能导航</div>',
                unsafe_allow_html=True,
            )
            for group_name, labels in nav_groups:
                st.markdown(
                    f'<div class="sidebar-nav-group">{group_name}</div>',
                    unsafe_allow_html=True,
                )
                for label in labels:
                    if st.button(
                        format_sidebar_nav_label(label),
                        key=f"sidebar_nav_{label}",
                        type=(
                            "primary"
                            if label == selected_nav
                            else "secondary"
                        ),
                        width="stretch",
                    ):
                        st.session_state.main_nav = label
                        st.session_state.admin_console_page = "工作台"
                        st.rerun()
        care_mode = st.toggle(
            "关怀模式",
            value=st.session_state.get("care_mode", False),
            key="care_mode_toggle",
            help="放大文字并增强关键状态对比度。",
        )
        st.session_state.care_mode = care_mode
        api_key = ""
        with st.expander("设置与安全说明", expanded=False):
            if care_mode:
                st.caption("关怀模式已开启：大字与高对比。")
            st.caption("默认本地处理；启用第三方模型前需要单独同意。")
            if is_admin:
                api_key = st.text_input(
                    "大模型 API Key（可选）",
                    type="password",
                    key="sidebar_api_key",
                )
                st.caption("留空时使用本地 .env 配置。")
        if st.button("退出登录", width="stretch", key="logout_button"):
            backend.auth_logout()
            _clear_auth_state()
            st.rerun()
        if is_admin:
            return api_key
        return ""


def store_companion_response(agent_response: dict) -> None:
    st.session_state.companion_cues = agent_response.get("risk_cues", [])
    st.session_state.companion_safety_alert = agent_response.get(
        "safety_alert", False
    )
    st.session_state.companion_engine = agent_response.get("engine", "local")
    st.session_state.companion_llm_error = agent_response.get("llm_error")
    st.session_state.companion_memory = agent_response.get("memory", {})
    st.session_state.companion_memory_summary = agent_response.get(
        "memory_summary", ""
    )
    st.session_state.companion_latency_ms = agent_response.get("latency_ms", 0)
    st.session_state.companion_reason = agent_response.get("fastpath_reason", "")
    st.session_state.companion_prompt_version = agent_response.get(
        "last_prompt_version", ""
    )
    st.session_state.companion_clinical_alert = agent_response.get("clinical_alert")
    st.session_state.companion_scale_evidence = agent_response.get(
        "scale_evidence", []
    )
    st.session_state.companion_focus = agent_response.get("focus", "")
    st.session_state.companion_positive_context = agent_response.get(
        "positive_context", ""
    )
    st.session_state.companion_protective_factors = agent_response.get(
        "protective_factors", []
    )
    st.session_state.companion_alliance_repair_count = agent_response.get(
        "alliance_repair_count", 0
    )
    st.session_state.companion_accepted_actions = agent_response.get(
        "accepted_actions", []
    )
    st.session_state.companion_guidance_titles = agent_response.get(
        "last_guidance_titles", []
    )
    st.session_state.companion_safety_plan_status = agent_response.get(
        "safety_plan_status", ""
    )
    st.session_state.companion_clinical_findings = agent_response.get(
        "clinical_findings", {}
    )
    st.session_state.companion_clinical_summary = agent_response.get(
        "clinical_summary", ""
    )
    st.session_state.companion_support_preference = agent_response.get(
        "support_preference", ""
    )
    st.session_state.companion_general_medical_title = agent_response.get(
        "general_medical_title", ""
    )
    st.session_state.companion_medical_sources = agent_response.get(
        "medical_sources", []
    )


def store_interview_response(agent_response: dict) -> None:
    st.session_state.agent_cues = agent_response.get("risk_cues", [])
    st.session_state.agent_topic = agent_response.get("topic", "")
    st.session_state.safety_alert = agent_response.get("safety_alert", False)
    st.session_state.agent_engine = agent_response.get("engine", "local")
    st.session_state.agent_llm_error = agent_response.get("llm_error")
    st.session_state.agent_memory = agent_response.get("memory", {})
    st.session_state.agent_memory_summary = agent_response.get(
        "memory_summary", ""
    )
    st.session_state.agent_latency_ms = agent_response.get("latency_ms", 0)
    st.session_state.agent_reason = agent_response.get("fastpath_reason", "")
    st.session_state.agent_prompt_version = agent_response.get(
        "last_prompt_version", ""
    )
    st.session_state.agent_clinical_alert = agent_response.get("clinical_alert")
    st.session_state.agent_scale_evidence = agent_response.get("scale_evidence", [])
    st.session_state.agent_covered_topics = agent_response.get("covered_topics", [])
    st.session_state.agent_skipped_topics = agent_response.get("skipped_topics", [])
    st.session_state.agent_focus = agent_response.get("focus", "")
    st.session_state.agent_positive_context = agent_response.get(
        "positive_context", ""
    )
    st.session_state.agent_protective_factors = agent_response.get(
        "protective_factors", []
    )
    st.session_state.agent_alliance_repair_count = agent_response.get(
        "alliance_repair_count", 0
    )
    st.session_state.agent_accepted_actions = agent_response.get(
        "accepted_actions", []
    )
    st.session_state.agent_guidance_titles = agent_response.get(
        "last_guidance_titles", []
    )
    st.session_state.agent_safety_plan_status = agent_response.get(
        "safety_plan_status", ""
    )
    st.session_state.agent_clinical_findings = agent_response.get(
        "clinical_findings", {}
    )
    st.session_state.agent_clinical_summary = agent_response.get(
        "clinical_summary", ""
    )
    st.session_state.agent_support_preference = agent_response.get(
        "support_preference", ""
    )
    st.session_state.agent_general_medical_title = agent_response.get(
        "general_medical_title", ""
    )
    st.session_state.agent_medical_sources = agent_response.get(
        "medical_sources", []
    )
    st.session_state.agent_clinical_agenda = agent_response.get(
        "clinical_agenda", []
    )


INTERVIEW_QUICK_REPLIES = {
    "sleep": [
        ("我通常凌晨后才睡", "我通常要到凌晨以后才睡。"),
        ("起床时间不太固定", "我的起床时间不太固定。"),
        ("我想先固定起床时间", "我想先试着固定起床时间。"),
    ],
    "mood": [
        ("这种感受持续一阵了", "这种难受的感受已经持续一阵子了。"),
        ("已经影响日常生活", "最近这种心情已经影响到日常生活了。"),
        ("我想先说说原因", "我想先说说最近让我难受的原因。"),
    ],
    "interest": [
        ("以前喜欢的事变少了", "以前喜欢做的事，现在明显做得少了。"),
        ("最近提不起劲", "最近很多事情都提不起劲。"),
        ("我想慢慢说", "我想慢慢说说最近的变化。"),
    ],
    "somatic": [
        ("身体一直不舒服", "最近身体一直不太舒服。"),
        ("已经影响做事", "这种不舒服已经影响我日常做事了。"),
        ("我想说说具体部位", "我想具体说说哪里最不舒服。"),
    ],
    "social": [
        ("最近很少和人说话", "最近很少有机会和别人说话。"),
        ("有时会觉得孤单", "一个人待着时，有时会觉得孤单。"),
        ("我想说说和家人的情况", "我想说说最近和家人的相处。"),
    ],
    "cognition": [
        ("最近确实容易忘事", "最近确实比以前更容易忘事。"),
        ("注意力不太集中", "最近做事时注意力不太集中。"),
        ("已经影响日常做事", "这些变化已经影响我平时做事了。"),
    ],
    "negative_cognition": [
        ("有时觉得自己没用", "有时会觉得自己成了负担。"),
        ("最近常觉得没盼头", "最近常觉得生活没什么盼头。"),
        ("我想说说具体想法", "我想具体说说最近这些想法。"),
    ],
}

INTERVIEW_DEFAULT_QUICK_REPLIES = [
    ("补充发生多久了", "这种情况大概持续一段时间了。"),
    ("说说对生活的影响", "这件事已经对日常生活有些影响。"),
    ("我想换个话题", "我想先换个话题。"),
]

INTERVIEW_SAFETY_QUICK_REPLIES = [
    ("我现在是安全的", "我现在是安全的。"),
    ("身边有人陪着", "现在我身边有人陪着。"),
    ("我需要马上帮助", "我现在需要马上联系专业人员或急救。"),
]


def render_interview_quick_replies() -> None:
    messages = st.session_state.get("messages") or []
    topic = str(st.session_state.get("agent_topic") or "")
    if st.session_state.get("safety_alert"):
        suggestions = list(INTERVIEW_SAFETY_QUICK_REPLIES)
    else:
        suggestions = list(
            INTERVIEW_QUICK_REPLIES.get(
                topic,
                INTERVIEW_DEFAULT_QUICK_REPLIES,
            )
        )
        suggestions.append(("换个话题", "我想换个话题。"))
    st.caption("快捷回答会随当前访谈重点更新，也可以直接在下方输入自己的想法。")
    columns = st.columns(len(suggestions))
    message_index = len(messages)
    for index, (label, text) in enumerate(suggestions):
        with columns[index]:
            if st.button(
                label,
                key=f"interview_quick_reply_{message_index}_{index}",
                width="stretch",
            ):
                st.session_state.interview_pending_input = text
                st.rerun()


def render_companion_chat(api_key: str) -> None:
    st.markdown(
        """
        <div class="panel-kicker">陪伴对话</div>
        <div class="panel-title">日常陪伴式聊天</div>
        <div class="panel-copy">这段对话不进入风险评分，只用于陪伴交流。</div>
        """,
        unsafe_allow_html=True,
    )

    button_col, hint_col = st.columns([0.28, 0.72])
    with button_col:
        if st.button("清空陪伴对话", width="stretch"):
            reset_companion_conversation()
            st.rerun()
    with hint_col:
        st.caption("切回“温情问询”可继续做风险筛查。")

    chat_box = st.container(
        key="companion_chat_panel",
        height=420,
    )
    with chat_box:
        for msg in st.session_state.companion_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["text"])

    companion_md = conversation_export_markdown(
        st.session_state.companion_messages,
        "companion",
        st.session_state.companion_cues,
        st.session_state.companion_safety_alert,
        memory=st.session_state.get("companion_memory") or {},
        guidance_titles=st.session_state.get("companion_guidance_titles") or [],
        accepted_actions=st.session_state.get("companion_accepted_actions") or [],
        safety_plan_status=st.session_state.get(
            "companion_safety_plan_status", ""
        ),
        clinical_summary=st.session_state.get("companion_clinical_summary", ""),
        support_preference=st.session_state.get(
            "companion_support_preference", ""
        ),
        general_medical_title=st.session_state.get(
            "companion_general_medical_title", ""
        ),
        medical_sources=st.session_state.get("companion_medical_sources") or [],
    )
    st.download_button(
        "导出对话记录",
        data=companion_md.encode("utf-8"),
        file_name=f"companion_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
        mime="text/markdown",
        key="export_companion_chat",
    )

    user_input = st.chat_input("随便聊聊，说说今天的天气、家常，或者心里想说的话")
    if user_input:
        st.session_state.companion_messages.append({"role": "user", "text": user_input})
        try:
            with st.spinner("正在接上下一句"):
                agent_response = backend.agent_chat(
                    messages=st.session_state.companion_messages,
                    context={
                        "mode": "companion",
                        "api_key": api_key,
                        "cloud_consent": st.session_state.get(
                            "cloud_consent", False
                        ),
                    },
                    session_id=st.session_state.companion_session_id,
                )
            store_companion_response(agent_response)
            reply = agent_response.get("reply") or "我在听，您继续说。"
        except Exception:
            reply = "抱歉，刚才没有成功回复。请您再说一次，我会继续听着。"
            st.session_state.companion_engine = "local"
            st.session_state.companion_llm_error = "请求失败"
        st.session_state.companion_messages.append({"role": "assistant", "text": reply})
        st.rerun()

    st.caption(
        dialogue_engine_caption(
            st.session_state.companion_engine,
            st.session_state.get("companion_reason", ""),
            st.session_state.get("companion_latency_ms", 0),
            st.session_state.get("companion_prompt_version", ""),
        )
    )
    companion_alert = st.session_state.get("companion_clinical_alert")
    if companion_alert:
        st.error(
            f"安全提醒：{companion_alert.get('message', '请尽快联系家人或医生评估。')}"
        )
    with st.expander("本轮对话记忆", expanded=False):
        memory = st.session_state.get("companion_memory") or {}
        if memory:
            for key, value in memory.items():
                st.markdown(f"- **{key}**：{value}")
        else:
            st.caption("还没有记录到明确的个人信息。")
        if st.session_state.get("companion_memory_summary"):
            st.caption(f"早前摘要：{st.session_state.companion_memory_summary}")
        if st.session_state.get("companion_focus"):
            st.caption(f"本轮重点：{st.session_state.companion_focus}")
        if st.session_state.get("companion_positive_context"):
            st.caption(
                f"同时确认：{st.session_state.companion_positive_context}"
            )
        if st.session_state.get("companion_protective_factors"):
            st.caption(
                "保护因素："
                + "、".join(st.session_state.companion_protective_factors)
            )
        if st.session_state.get("companion_alliance_repair_count"):
            st.caption(
                "已根据您的反馈调整对话方式 "
                f"{st.session_state.companion_alliance_repair_count} 次"
            )
        if st.session_state.get("companion_accepted_actions"):
            st.caption(
                "已确认行动："
                + "、".join(st.session_state.companion_accepted_actions)
            )
        if st.session_state.get("companion_guidance_titles"):
            st.caption(
                "本轮支持策略："
                + "、".join(st.session_state.companion_guidance_titles)
            )
        if st.session_state.get("companion_clinical_summary"):
            st.caption(
                "临床访谈摘要："
                + st.session_state.companion_clinical_summary
            )
        if st.session_state.get("companion_support_preference"):
            preference_label = {
                "listen": "先倾听",
                "action": "一起想办法",
                "both": "倾听并一起想办法",
            }.get(st.session_state.companion_support_preference, "")
            if preference_label:
                st.caption(f"支持偏好：{preference_label}")
        if st.session_state.get("companion_general_medical_title"):
            st.caption(
                "医学知识线索："
                + st.session_state.companion_general_medical_title
            )
        for source in st.session_state.get("companion_medical_sources") or []:
            title = source.get("title_zh") or source.get("title") or "医学科普"
            url = source.get("url") or ""
            st.caption(
                "MedlinePlus 参考："
                + (f"[{title}]({url})" if url else title)
            )
        evidence = st.session_state.get("companion_scale_evidence") or []
        if evidence:
            st.markdown("**量表核对提示**")
            for item in evidence:
                st.caption(
                    f"PHQ-9 第 {item['item']} 项（{item['label']}）："
                    f"{'、'.join(item['cues'])}，需量表确认"
                )
    if st.session_state.companion_safety_alert:
        st.error(
            "对话中出现了需要关注的安全表达。请优先联系家人或医生；"
            "全国心理援助热线 12356，紧急情况请拨打 120 / 110。"
        )
        safety_status = {
            "checking": "正在确认当前安全与可联系的人",
            "support_confirmed": "已确认有人陪伴，建议今天继续联系专业人员",
            "emergency_referral": "已进入紧急求助提示，请立即联系真人帮助",
        }.get(st.session_state.get("companion_safety_plan_status"), "")
        if safety_status:
            st.caption(safety_status)


SCALE_ITEM_TOPICS = {
    "cesd10": [
        "mood", "cognition", "mood", "somatic", "interest", "mood",
        "sleep", "interest", "social", "negative_cognition",
    ],
    "phq9": [
        "interest", "mood", "sleep", "somatic", "somatic", "negative_cognition",
        "cognition", "somatic", "negative_cognition",
    ],
    "gds15": [
        "mood", "interest", "mood", "interest", "negative_cognition", "sleep",
        "mood", "negative_cognition", "social", "cognition",
        "negative_cognition", "negative_cognition", "somatic",
        "negative_cognition", "social",
    ],
    "hamd24": [
        "mood", "negative_cognition", "negative_cognition", "sleep", "sleep",
        "sleep", "interest", "somatic", "somatic", "mood", "somatic",
        "somatic", "somatic", "somatic", "somatic", "somatic", "cognition",
        "mood", "mood", "negative_cognition", "cognition", "interest",
        "negative_cognition", "negative_cognition",
    ],
}

ASSESSMENT_TOPIC_LABELS = {
    "mood": "情绪低落",
    "interest": "兴趣与愉悦感",
    "sleep": "睡眠",
    "somatic": "身体不适与精力",
    "cognition": "注意力和记忆",
    "social": "社交联系",
    "negative_cognition": "无望、自责或安全感受",
}


def calculate_scale_result(scale_key: str, answers: list[int | None]) -> dict:
    scorers = {
        "cesd10": score_cesd10,
        "phq9": score_phq9,
        "gds15": score_gds15,
        "hamd24": score_hamd24,
    }
    score = scorers[scale_key](answers)
    return {
        "scale_score": score,
        "scale_level": severity_level(score, scale_key),
    }


def derive_scale_focus(scale_key: str, answers: list[int | None]) -> dict:
    values = [float(answer or 0) for answer in answers]
    if scale_key == "cesd10":
        values = [
            3.0 - value if index in {4, 7} else value
            for index, value in enumerate(values)
        ]
    elif scale_key == "gds15":
        positive_yes = {1, 2, 3, 5, 7, 8, 9, 11, 13, 14}
        values = [
            value if index in positive_yes else 1.0 - value
            for index, value in enumerate(values)
        ]
    topic_scores: dict[str, float] = {}
    for index, value in enumerate(values):
        topic = SCALE_ITEM_TOPICS[scale_key][index]
        topic_scores[topic] = topic_scores.get(topic, 0.0) + value
    focus_topic = max(topic_scores, key=topic_scores.get)
    return {
        "focus_topic": focus_topic,
        "focus_label": ASSESSMENT_TOPIC_LABELS[focus_topic],
        "focus_item": SCALE_ITEMS[scale_key][
            max(range(len(values)), key=lambda index: values[index])
        ],
    }


def assessment_context_greeting(prefill: dict) -> str:
    level = prefill.get("scale_level")
    focus_label = prefill.get("focus_label") or "近期感受"
    profile_context = (
        f"{int(prefill.get('age', 60))} 岁、"
        f"共病 {int(prefill.get('comorbidity_count', 0))} 项"
    )
    if level in {"normal"}:
        lead = "前面的量表和基本情况我已经看过了，结果总体平稳。"
    elif level in {"depression_risk", "moderate", "moderately_severe", "severe"}:
        lead = (
            "前面的量表和基本情况我已经看过了，"
            f"其中{focus_label}这一方面比较值得继续了解。"
        )
    else:
        lead = "前面的量表和基本情况我已经看过了。"
    return (
        f"{lead}结合您填写的{profile_context}和量表结果，"
        "接下来不用重复做题，我想再了解几个具体生活场景。"
        "先说最近让您最在意的一件事，可以吗？"
    )


def render_assessment(api_key: str) -> None:
    assessment_stage = st.session_state.get("assessment_stage", "setup")
    st.markdown(
        """
        <section class="assessment-hero">
            <div class="assessment-hero-grid">
                <div class="assessment-hero-main">
                    <div class="assessment-eyebrow">Risk screening · 01</div>
                    <div class="assessment-title-row">
                        <h2>抑郁风险筛查</h2>
                        <span class="assessment-local-badge"><i></i>本地优先</span>
                    </div>
                    <p>填写背景与量表，再进行一轮简短访谈；系统会同步整理量表、语言和可用行为线索。</p>
                </div>
                <aside class="assessment-evidence-panel">
                    <div class="evidence-panel-label">Evidence inputs</div>
                    <div class="evidence-panel-row"><b>01</b><span>对话语言</span><small>NLP</small></div>
                    <div class="evidence-panel-row"><b>02</b><span>量表结构</span><small>SCALE</small></div>
                    <div class="evidence-panel-row"><b>03</b><span>背景与共病</span><small>CONTEXT</small></div>
                    <div class="evidence-panel-row"><b>04</b><span>行为信号</span><small>MODAL</small></div>
                </aside>
            </div>
            <div class="assessment-steps">
                <span><b>01</b>评估方式</span>
                <span><b>02</b>背景与量表</span>
                <span><b>03</b>半结构化访谈</span>
                <span><b>04</b>风险解释</span>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    has_dialogue_turn = any(
        message.get("role") == "user"
        for message in st.session_state.get("messages", [])
    )
    active_assessment_step = (
        1
        if assessment_stage == "setup"
        else 3
        if has_dialogue_turn
        else 2
    )
    st.markdown(
        f"""
        <div class="assessment-floating-toolbar" role="progressbar"
             aria-label="评估进度" aria-valuemin="1" aria-valuemax="3"
             aria-valuenow="{active_assessment_step}">
            <div class="assessment-tool {'is-active' if active_assessment_step == 1 else 'is-done'}">
                <span class="assessment-tool-index">01</span>
                <span class="assessment-tool-copy">
                    <b>填写资料</b>
                    <small>Profile & Scale</small>
                </span>
            </div>
            <div class="assessment-tool {'is-active' if active_assessment_step == 2 else 'is-done' if active_assessment_step > 2 else ''}">
                <span class="assessment-tool-index">02</span>
                <span class="assessment-tool-copy">
                    <b>对话访谈</b>
                    <small>Contextual Interview</small>
                </span>
            </div>
            <div class="assessment-tool {'is-active' if active_assessment_step == 3 else ''}">
                <span class="assessment-tool-index">03</span>
                <span class="assessment-tool-copy">
                    <b>风险解释</b>
                    <small>Evidence & Result</small>
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <style>
        @media (min-width: 1000px) {
            .block-container {
                padding-right: 14rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    if assessment_stage == "dialogue":
        st.markdown(
            """
            <style>
            .st-key-assessment_setup_panel,
            .st-key-assessment_user_panel {
                display: none !important;
            }
            div[data-testid="stHorizontalBlock"]:has(.st-key-interview_chat_panel)
              > div[data-testid="stColumn"]:first-child {
                display: none !important;
            }
            div[data-testid="stHorizontalBlock"]:has(.st-key-interview_chat_panel)
              > div[data-testid="stColumn"]:last-child {
                flex: 1 1 100% !important;
                width: 100% !important;
                max-width: 100% !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

    with st.container(key="assessment_setup_panel", border=True):
        st.markdown(
            """
            <div class="setup-panel-head">
                <strong>筛查设置</strong>
                <span>确认数据边界、交流方式和保存策略后开始填写。</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        control_cols = st.columns([0.30, 0.44, 0.26], gap="medium")
        with control_cols[0]:
            st.markdown(
                """
                <div class="assessment-setting-label">数据边界</div>
                <div class="assessment-setting-copy">默认本地处理；第三方增强会先脱敏。</div>
                """,
                unsafe_allow_html=True,
            )
            cloud_consent = st.toggle(
                "允许第三方模型增强",
                value=st.session_state.get("cloud_consent", False),
                key="cloud_consent_toggle",
                help=(
                    "默认关闭。开启后，年龄、性别、共病和量表分数可作为对话上下文；"
                    "姓名、住址、电话、证件号和邮箱仍会脱敏。"
                ),
            )
            st.session_state.cloud_consent = cloud_consent
            st.caption(
                "已开启脱敏后的第三方模型增强。"
                if cloud_consent
                else "本地规则与本地模型正在运行。"
            )

        with control_cols[1]:
            st.markdown(
                """
                <div class="assessment-setting-label">交流方式</div>
                <div class="assessment-setting-copy">温情问询进入筛查；日常陪伴不生成结论。</div>
                """,
                unsafe_allow_html=True,
            )
            if "conversation_mode_selector" not in st.session_state:
                st.session_state.conversation_mode_selector = st.session_state.get(
                    "conversation_mode", "interview"
                )
            mode = st.radio(
                "对话模式",
                options=["interview", "companion"],
                key="conversation_mode_selector",
                on_change=sync_conversation_mode,
                format_func=lambda x: "温情问询" if x == "interview" else "日常陪伴式聊天",
                horizontal=True,
                label_visibility="collapsed",
            )
            if mode in {"interview", "companion"}:
                st.session_state.conversation_mode = mode
            mode = st.session_state.get("conversation_mode", "interview")
            st.caption(
                "当前：温情问询 · 进入风险筛查"
                if mode == "interview"
                else "当前：日常陪伴 · 不进入风险评分"
            )

        with control_cols[2]:
            st.markdown(
                """
                <div class="assessment-setting-label">保存策略</div>
                <div class="assessment-setting-copy">需要历史趋势时开启，仅保存在本机。</div>
                """,
                unsafe_allow_html=True,
            )
            storage_consent = st.toggle(
                "将本次评估保存到当前设备",
                value=st.session_state.get("assessment_storage_consent", False),
                key="assessment_storage_consent_toggle",
                help="不勾选仍可查看和导出本次结果，但不会写入用户评估记录。",
            )
            st.caption(
                "保存后写入用户记录；不保存不影响本次结果。"
                if storage_consent
                else "本次结果不会写入用户历史。"
            )
        st.session_state.assessment_storage_consent = storage_consent

    if mode == "companion":
        render_companion_chat(api_key)
        return

    users = backend.list_users()
    user_by_id = {u["id"]: u for u in users}
    if st.session_state.active_user_id not in user_by_id:
        st.session_state.active_user_id = None
    loaded_id = st.session_state.get("profile_loaded_user_id")
    active_uid = st.session_state.active_user_id
    if active_uid:
        active_user_cache = user_by_id[active_uid]
        if (
            active_uid != loaded_id
            or active_user_cache.get("updated_at")
            != st.session_state.get("profile_loaded_updated_at")
        ):
            profile_to_state(active_user_cache)
            st.session_state.profile_loaded_user_id = active_uid
            st.session_state.profile_loaded_updated_at = active_user_cache.get("updated_at")

    with st.container(key="assessment_user_panel", border=True):
        st.markdown(
            """
            <div class="panel-kicker">档案联动</div>
            <div class="panel-title">当前用户</div>
            <div class="panel-copy">选择已有档案，或直接创建新的筛查对象。</div>
            """,
            unsafe_allow_html=True,
        )
        if users:
            options = [u["id"] for u in users]
            default_index = (
                options.index(st.session_state.active_user_id)
                if st.session_state.active_user_id in options
                else 0
            )
            selected = st.selectbox(
                "切换用户",
                options,
                index=default_index,
                format_func=lambda uid: user_by_id[uid]["name"],
                key="assessment_user_select",
            )
            if selected != st.session_state.active_user_id:
                st.session_state.active_user_id = selected
                st.session_state.profile_loaded_user_id = None
                st.rerun()
            active_user = user_by_id[selected]
            profile_col, act_col = st.columns(
                [0.72, 0.28], gap="medium", vertical_alignment="center"
            )
            with profile_col:
                name = active_user.get("name", "未命名")
                gender_cn = "女" if active_user.get("gender") != "male" else "男"
                st.markdown(
                    f'<div class="user-card" style="min-height:64px;padding:0.6rem 0.8rem;">'
                    f'<div class="user-avatar">{name[:1]}</div>'
                    f'<div class="user-card-body">'
                    f'<div class="user-card-name">{name}</div>'
                    f'<div style="color:var(--muted);font-size:0.85rem;">'
                    f"{active_user.get('age', '-')} 岁 · {gender_cn} · "
                    f"共病 {active_user.get('comorbidity_count', '-')} 项</div>"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
            with act_col:
                if st.button("更新档案", key="update_profile_from_form", width="stretch"):
                    updated = backend.update_user(
                        active_user["id"],
                        age=int(st.session_state.get("age", 74)),
                        gender="female" if st.session_state.get("gender", "女") == "女" else "male",
                        marital_status=(
                            "partner"
                            if st.session_state.get("marital", "有伴侣") == "有伴侣"
                            else "single"
                        ),
                        comorbidity_count=int(st.session_state.get("comorbidity", 2)),
                        self_rated_health=int(st.session_state.get("self_health", 3)),
                    )
                    st.session_state.profile_loaded_updated_at = (
                        updated.get("updated_at") if updated else None
                    )
                    st.toast("档案已更新")
                    st.rerun()
        else:
            active_user = None
            st.caption("还没有用户。填写下方姓名并保存，会自动同步到用户记录页。")

        st.caption("新用户")
        name_col, btn_col = st.columns([0.62, 0.38], vertical_alignment="center")
        with name_col:
            new_name = st.text_input(
                "新用户姓名 / 编号",
                key="new_user_name",
                placeholder="输入新用户姓名后创建",
                label_visibility="collapsed",
            )
        with btn_col:
            if st.button("创建用户并载入", type="primary", width="stretch"):
                new_name = (new_name or "").strip()
                if not new_name:
                    st.warning("请先填写姓名 / 编号")
                else:
                    created = backend.create_user(
                        name=new_name,
                        age=int(st.session_state.get("age", 74)),
                        gender=(
                            "female" if st.session_state.get("gender", "女") == "女" else "male"
                        ),
                        marital_status=(
                            "partner"
                            if st.session_state.get("marital", "有伴侣") == "有伴侣"
                            else "single"
                        ),
                        comorbidity_count=int(st.session_state.get("comorbidity", 2)),
                        self_rated_health=int(st.session_state.get("self_health", 3)),
                    )
                    st.session_state.active_user_id = created["id"]
                    st.session_state.selected_user_id = created["id"]
                    st.session_state.profile_loaded_user_id = created["id"]
                    st.session_state.profile_loaded_updated_at = created.get("updated_at")
                    st.rerun()

    if assessment_stage == "setup":
        left = st.container(key="assessment_input_panel")
        right = st.container(key="assessment_readiness_panel")
    else:
        left, right = st.columns([0.40, 0.60], gap="large")

    with left:
        with st.expander("基本信息与共病", expanded=True):
            basic_row_one = st.columns(3, gap="medium")
            with basic_row_one[0]:
                age = st.slider("年龄", 60, 95, key="age")
            with basic_row_one[1]:
                gender_label = st.selectbox("性别", ["女", "男"], key="gender")
                gender = "female" if gender_label == "女" else "male"
            with basic_row_one[2]:
                married_label = st.selectbox(
                    "婚姻状况",
                    ["有伴侣", "独居 / 丧偶 / 离异"],
                    key="marital",
                )
                married = married_label == "有伴侣"
            basic_row_two = st.columns(3, gap="medium")
            with basic_row_two[0]:
                comorbidity_count = st.slider(
                    "慢性病数量",
                    0,
                    8,
                    key="comorbidity",
                )
            with basic_row_two[1]:
                sleep_quality = st.select_slider(
                    "睡眠质量",
                    options=[1, 2, 3, 4],
                    format_func=lambda x: {
                        1: "很好",
                        2: "较好",
                        3: "一般",
                        4: "较差",
                    }[x],
                    key="sleep_quality",
                )
            with basic_row_two[2]:
                self_health = st.select_slider(
                    "自评健康",
                    options=[1, 2, 3, 4, 5],
                    format_func=lambda x: {
                        1: "很好",
                        2: "好",
                        3: "一般",
                        4: "较差",
                        5: "很差",
                    }[x],
                    key="self_health",
                )

        with st.expander("量表作答", expanded=True):
            scale_options = ["cesd10", "phq9", "gds15", "hamd24"]
            scale_key = st.selectbox(
                "量表",
                scale_options,
                format_func=lambda x: SCALE_SELECT_LABELS[x],
            )
            item_config = {
                "cesd10": (10, 3),
                "phq9": (9, 3),
                "gds15": (15, 1),
                "hamd24": (24, 4),
            }
            item_n, item_max = item_config[scale_key]
            answer_labels = {
                "cesd10": ["没有", "有时", "经常", "总是"],
                "phq9": ["没有", "几天", "一半以上", "几乎每天"],
                "gds15": ["否", "是"],
                "hamd24": ["无", "轻", "中", "重", "极重"],
            }[scale_key]
            answer_mode = st.segmented_control(
                "作答方式",
                options=["slider", "buttons"],
                default="buttons",
                format_func=lambda x: "滑动作答" if x == "slider" else "大按钮作答",
                key=f"scale_answer_mode_v2_{scale_key}",
            )
            answers = []
            for row_start in range(0, item_n, 2):
                row_cols = st.columns(2, gap="medium")
                for offset in range(2):
                    i = row_start + offset
                    if i >= item_n:
                        break
                    with row_cols[offset]:
                        with st.container(
                            key=f"scale_item_{scale_key}_{i}",
                        ):
                            question_label = (
                                f"{i + 1}. {SCALE_ITEMS[scale_key][i]}"
                            )
                            if answer_mode == "buttons":
                                answers.append(
                                    st.radio(
                                        question_label,
                                        options=list(range(item_max + 1)),
                                        index=None,
                                        format_func=(
                                            lambda value, labels=answer_labels:
                                            labels[value]
                                        ),
                                        key=f"scale_choice_{scale_key}_{i}",
                                        horizontal=True,
                                    )
                                )
                            else:
                                answers.append(
                                    st.slider(
                                        question_label,
                                        min_value=0,
                                        max_value=item_max,
                                        value=0,
                                        key=f"scale_{scale_key}_{i}",
                                    )
                                )
            if scale_key == "cesd10":
                st.caption("选项：0=没有或很少（<1天），1=有时（1-2天），2=经常（3-4天），3=大部分/所有时间（5-7天）。")
            elif scale_key == "phq9":
                st.caption("选项：0=没有，1=几天，2=一半以上的天数，3=几乎每天。")
            elif scale_key == "gds15":
                st.caption("选项：0=否，1=是。部分题目会反向计分，系统按量表规则自动处理。")
            elif scale_key == "hamd24":
                st.caption("部分题目会反向计分，系统按量表规则自动处理。")
            if scale_key == "hamd24":
                st.caption("选项：0=无症状，1=轻度，2=中度，3=重度，4=极重度。")
            answered_count = sum(answer is not None for answer in answers)
            scale_complete = answered_count == item_n
            st.markdown(
                f'<div class="scale-progress">'
                f'<span style="width:{answered_count / item_n:.1%};"></span>'
                f"</div>"
                f'<div class="scale-progress-label">量表完成度 '
                f"<b>{answered_count}/{item_n}</b></div>",
                unsafe_allow_html=True,
            )

        with st.expander("表情 / 行为线索", expanded=False):
            face_file = st.file_uploader("上传面部特征数据表（可选）", type=["csv"])
            expr_risk = 0.5
            if face_file is not None:
                try:
                    face_df = pd.read_csv(io.BytesIO(face_file.getvalue()))
                    expr = backend.expression_risk_from_openface(face_df)
                    expr_risk = expr["risk"]
                    st.metric("表情风险", f"{expr_risk:.0%}")
                    if expr.get("emotion_summary"):
                        st.json(expr["emotion_summary"])
                except Exception as exc:
                    st.warning(f"面部特征文件解析失败：{exc}")
            else:
                expr_risk = st.slider("表情风险（人工/视频摘要）", 0.0, 1.0, 0.5, 0.05)

    if assessment_stage == "dialogue":
        prefill = st.session_state.get("assessment_prefill") or {}
        if not prefill:
            st.session_state.assessment_stage = "setup"
            st.rerun()
        active_user = user_by_id.get(prefill.get("active_user_id"))
        age = int(prefill["age"])
        gender = str(prefill["gender"])
        married = bool(prefill["married"])
        comorbidity_count = int(prefill["comorbidity_count"])
        sleep_quality = int(prefill["sleep_quality"])
        self_health = int(prefill["self_rated_health"])
        scale_key = str(prefill["scale_name"])
        answers = list(prefill["answers"])
        item_n = int(prefill["item_n"])
        answered_count = item_n
        scale_complete = True
        expr_risk = float(prefill.get("expression_risk", 0.5))

    with right:
        if assessment_stage == "setup":
            scale_result = calculate_scale_result(scale_key, answers)
            focus = derive_scale_focus(scale_key, answers)
            st.markdown(
                """
                <div class="panel-kicker">Stage 01 · 资料准备</div>
                <div class="panel-title">确认后进入对话</div>
                <div class="panel-copy">
                    基本信息和量表只填写一次。进入对话后，Agent 会据此选择重点，
                    不会重复询问已经填过的内容。
                </div>
                """,
                unsafe_allow_html=True,
            )
            summary_cols = st.columns(2)
            summary_cols[0].metric(
                "量表完成度",
                f"{answered_count}/{item_n}",
            )
            summary_cols[1].metric(
                f"{SCALE_SELECT_LABELS[scale_key].split('｜')[0]} 得分",
                (
                    f"{scale_result['scale_score']:.0f}"
                    if scale_result["scale_score"] is not None
                    else "-"
                ),
                help="量表得分会在进入对话后作为访谈背景，不替代对话综合判断。",
            )
            if scale_result.get("scale_level"):
                st.caption(
                    "量表等级："
                    + SCALE_LEVEL_LABELS.get(
                        scale_result["scale_level"],
                        scale_result["scale_level"],
                    )
                    + f" · 当前重点：{focus['focus_label']}"
                )
            if active_user:
                st.caption(
                    f"筛查对象：{active_user.get('name', '未命名')} · "
                    f"{age} 岁 · "
                    f"{'女' if gender == 'female' else '男'} · "
                    f"共病 {comorbidity_count} 项"
                )
            else:
                st.warning("请先选择已有用户，或创建一个新用户后再开始对话。")
            if not scale_complete:
                st.info(f"还需要完成 {item_n - answered_count} 道量表题。")
            ready = bool(active_user) and scale_complete
            if st.button(
                "完成填写，进入对话",
                type="primary",
                width="stretch",
                disabled=not ready,
                key="start_assessment_dialogue",
            ):
                prefill = {
                    "active_user_id": active_user["id"],
                    "age": age,
                    "gender": gender,
                    "married": married,
                    "comorbidity_count": comorbidity_count,
                    "sleep_quality": sleep_quality,
                    "self_rated_health": self_health,
                    "scale_name": scale_key,
                    "answers": answers,
                    "item_n": item_n,
                    "scale_score": scale_result["scale_score"],
                    "scale_level": scale_result["scale_level"],
                    "focus_topic": focus["focus_topic"],
                    "focus_label": focus["focus_label"],
                    "focus_item": focus["focus_item"],
                    "expression_risk": expr_risk,
                }
                st.session_state.assessment_prefill = prefill
                st.session_state.assessment_stage = "dialogue"
                reset_conversation()
                st.session_state.messages = [
                    {
                        "role": "assistant",
                        "text": assessment_context_greeting(prefill),
                    }
                ]
                st.rerun()
            st.stop()

        prefill = st.session_state.get("assessment_prefill") or {}
        context_cols = st.columns([0.78, 0.22], vertical_alignment="center")
        with context_cols[0]:
            st.markdown(
                f"""
                <div class="doc-block">
                <b>本次访谈背景</b><br>
                {active_user.get('name', '未命名')} · {age} 岁 ·
                {'女' if gender == 'female' else '男'} ·
                共病 {comorbidity_count} 项 ·
                睡眠质量 {sleep_quality}/4 · 自评健康 {self_health}/5<br>
                量表：{SCALE_LABELS[scale_key]} · {prefill.get('scale_score', '-')} 分 ·
                当前重点：{prefill.get('focus_label', '-')}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with context_cols[1]:
            if st.button(
                "返回修改",
                width="stretch",
                key="return_assessment_setup",
            ):
                st.session_state.assessment_stage = "setup"
                st.session_state.assessment_prefill = None
                reset_conversation()
                st.rerun()
        if active_user:
            history = backend.list_assessments(active_user["id"])
            if history:
                latest = history[0]
                risk_text = {
                    "low": "低风险",
                    "medium": "中风险",
                    "high": "高风险",
                }.get(latest.get("risk_level"), "")
                st.caption(
                    f"{active_user['name']} · 最近评估 "
                    f"{float(latest.get('depression_probability') or 0):.0%} {risk_text}"
                )
            else:
                st.caption(f"{active_user['name']} · 暂无历史评估，保存后可在用户记录页查看趋势")
        else:
            st.caption("当前未选择用户，可在上方填写姓名创建。")
        st.markdown(
            """
            <div class="panel-kicker">半结构化访谈</div>
            <div class="panel-title">对话访谈</div>
            <div class="panel-copy">回答会结合背景与量表实时更新风险解释。</div>
            """,
            unsafe_allow_html=True,
        )
        action_cols = st.columns([0.34, 0.30, 0.36])
        with action_cols[0]:
            if st.button("填入高风险示例回答", width="stretch"):
                fill_high_risk_demo()
                st.rerun()
        with action_cols[1]:
            if st.button("清空对话", width="stretch"):
                reset_conversation()
                st.rerun()
        with action_cols[2]:
            st.caption("问题会随回答动态调整")

        chat_box = st.container(
            key="interview_chat_panel",
            height=340,
        )
        with chat_box:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["text"])

        render_interview_quick_replies()

        conversation_md = conversation_export_markdown(
            st.session_state.messages,
            "interview",
            st.session_state.agent_cues,
            st.session_state.safety_alert,
            memory=st.session_state.get("agent_memory") or {},
            guidance_titles=st.session_state.get("agent_guidance_titles") or [],
            accepted_actions=st.session_state.get("agent_accepted_actions") or [],
            safety_plan_status=st.session_state.get(
                "agent_safety_plan_status", ""
            ),
            clinical_summary=st.session_state.get("agent_clinical_summary", ""),
            support_preference=st.session_state.get(
                "agent_support_preference", ""
            ),
            general_medical_title=st.session_state.get(
                "agent_general_medical_title", ""
            ),
            medical_sources=st.session_state.get("agent_medical_sources") or [],
        )
        st.download_button(
            "导出对话记录",
            data=conversation_md.encode("utf-8"),
            file_name=f"interview_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown",
            key="export_interview_chat",
        )

        typed_input = st.chat_input("回答上面的问题，或直接写下自己的想法")
        user_input = typed_input or st.session_state.pop(
            "interview_pending_input",
            None,
        )
        if user_input:
            st.session_state.messages.append({"role": "user", "text": user_input})
            agent_context = {
                "age": age,
                "gender": gender,
                "married": married,
                "comorbidity_count": comorbidity_count,
                "sleep_quality": sleep_quality,
                "self_rated_health": self_health,
                "scale_name": scale_key,
                "scale_score": prefill.get("scale_score"),
                "scale_level": prefill.get("scale_level"),
                "focus_topic": prefill.get("focus_topic"),
                "focus_label": prefill.get("focus_label"),
                "focus_item": prefill.get("focus_item"),
                "api_key": api_key,
                "cloud_consent": st.session_state.get("cloud_consent", False),
                "mode": "interview",
            }
            try:
                with st.spinner("正在接上下一句"):
                    agent_response = backend.agent_chat(
                        messages=st.session_state.messages,
                        context=agent_context,
                        session_id=st.session_state.session_id,
                    )
                store_interview_response(agent_response)
                reply = agent_response.get("reply") or "我还在听，您继续说。"
            except Exception:
                reply = "抱歉，刚才没有成功回复。请您再说一次，我会继续接着听。"
                st.session_state.agent_engine = "local"
                st.session_state.agent_llm_error = "请求失败"
            st.session_state.messages.append({"role": "assistant", "text": reply})
            st.rerun()

        st.caption(
            dialogue_engine_caption(
                st.session_state.agent_engine,
                st.session_state.get("agent_reason", ""),
                st.session_state.get("agent_latency_ms", 0),
                st.session_state.get("agent_prompt_version", ""),
            )
        )
        clinical_alert = st.session_state.get("agent_clinical_alert")
        if clinical_alert:
            st.error(
                f"安全提醒：{clinical_alert.get('message', '请尽快联系家人或医生评估。')}"
            )
        with st.expander("本轮对话记忆", expanded=False):
            memory = st.session_state.get("agent_memory") or {}
            covered = st.session_state.get("agent_covered_topics") or []
            skipped = st.session_state.get("agent_skipped_topics") or []
            if memory:
                for key, value in memory.items():
                    st.markdown(f"- **{key}**：{value}")
            else:
                st.caption("还没有记录到姓名、年龄、居住地或爱好等信息。")
            if covered:
                st.caption("已覆盖主题：" + "、".join(str(item) for item in covered))
            if skipped:
                st.caption("已跳过主题：" + "、".join(str(item) for item in skipped))
            if st.session_state.get("agent_memory_summary"):
                st.caption(f"早前摘要：{st.session_state.agent_memory_summary}")
            if st.session_state.get("agent_focus"):
                st.caption(f"本轮重点：{st.session_state.agent_focus}")
            if st.session_state.get("agent_positive_context"):
                st.caption(
                    f"同时确认：{st.session_state.agent_positive_context}"
                )
            if st.session_state.get("agent_protective_factors"):
                st.caption(
                    "保护因素："
                    + "、".join(st.session_state.agent_protective_factors)
                )
            if st.session_state.get("agent_alliance_repair_count"):
                st.caption(
                    "已根据您的反馈调整对话方式 "
                    f"{st.session_state.agent_alliance_repair_count} 次"
                )
            if st.session_state.get("agent_accepted_actions"):
                st.caption(
                    "已确认行动："
                    + "、".join(st.session_state.agent_accepted_actions)
                )
            if st.session_state.get("agent_guidance_titles"):
                st.caption(
                    "本轮支持策略："
                    + "、".join(st.session_state.agent_guidance_titles)
                )
            if st.session_state.get("agent_clinical_summary"):
                st.caption(
                    "临床访谈摘要："
                    + st.session_state.agent_clinical_summary
                )
            if st.session_state.get("agent_support_preference"):
                preference_label = {
                    "listen": "先倾听",
                    "action": "一起想办法",
                    "both": "倾听并一起想办法",
                }.get(st.session_state.agent_support_preference, "")
                if preference_label:
                    st.caption(f"支持偏好：{preference_label}")
            if st.session_state.get("agent_general_medical_title"):
                st.caption(
                    "医学知识线索："
                    + st.session_state.agent_general_medical_title
                )
            for source in st.session_state.get("agent_medical_sources") or []:
                title = source.get("title_zh") or source.get("title") or "医学科普"
                url = source.get("url") or ""
                st.caption(
                    "MedlinePlus 参考："
                    + (f"[{title}]({url})" if url else title)
                )
            evidence = st.session_state.get("agent_scale_evidence") or []
            if evidence:
                st.markdown("**量表核对提示**")
                for item in evidence:
                    st.caption(
                        f"PHQ-9 第 {item['item']} 项（{item['label']}）："
                        f"{'、'.join(item['cues'])}，需量表确认"
                    )
        if st.session_state.safety_alert:
            st.error(
                "对话中出现了需要关注的安全表达。请优先联系家人或医生；"
                "全国心理援助热线 12356，紧急情况请拨打 120 / 110。"
            )
            safety_status = {
                "checking": "正在确认当前安全与可联系的人",
                "support_confirmed": "已确认有人陪伴，建议今天继续联系专业人员",
                "emergency_referral": "已进入紧急求助提示，请立即联系真人帮助",
            }.get(st.session_state.get("agent_safety_plan_status"), "")
            if safety_status:
                st.caption(safety_status)
        if st.session_state.agent_cues:
            st.markdown(
                "**已识别风险线索：** "
                + " ".join(
                    f'<span class="status-pill status-wait">{cue}</span>'
                    for cue in st.session_state.agent_cues
                ),
                unsafe_allow_html=True,
            )

        user_messages = [m for m in st.session_state.messages if m["role"] == "user"]
        if not user_messages:
            st.info(
                "请先完成至少一轮对话。系统会结合刚才的量表、基本信息和对话内容生成综合结果。"
            )
            return
        demographics = {
            "age": age,
            "gender": gender,
            "married": married,
            "comorbidity_count": comorbidity_count,
            "sleep_quality": sleep_quality,
            "self_rated_health": self_health,
        }
        scale_answers = {scale_key: answers}

        completer = None
        if (
            (api_key or os.getenv("OPENAI_API_KEY"))
            and st.session_state.get("cloud_consent", False)
        ):
            try:
                from elderly_depression.models.llm_assessor import openai_completer

                completer = openai_completer(api_key=api_key or None)
            except Exception as exc:
                st.warning(f"大模型未启用：{exc}")

        mpdd_risk = st.session_state.get("mpdd_inference_risk")
        result = backend.run_assessment(
            transcript=user_messages,
            scale_answers=scale_answers,
            demographics=demographics,
            expression_summary={"risk": expr_risk},
            scale_name=scale_key,
            mpdd_risk=mpdd_risk,
            language_cues=st.session_state.agent_cues,
            llm_complete=completer,
        )

        prob = result["depression_probability"]
        level = result["risk_level"]
        level_map = {"low": ("低风险", "#16a34a"), "medium": ("中风险", "#f59e0b"), "high": ("高风险", "#dc2626")}
        level_text, level_color = level_map[level]
        st.markdown(
            """
            <div class="assessment-result-head">
                <div class="panel-kicker">本次评估结果</div>
                <div class="panel-title">风险概率与构成</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<span class="risk-badge" style="color:{level_color};">{level_text}</span> '
            f"<span style='color:var(--muted);font-size:0.85rem;'>依据对话、量表、共病与表情线索</span>",
            unsafe_allow_html=True,
        )
        quality = result.get("data_quality") or {}
        signal_labels = {
            "dialogue": "对话",
            "scale": "量表",
            "demographics": "背景",
            "expression": "表情",
            "mpdd": "MPDD",
        }
        available_signal_labels = [
            signal_labels.get(item, item)
            for item in quality.get("available_signals", [])
        ]
        st.markdown(
            f'<div class="quality-strip">'
            f'<span>量表 {quality.get("scale_items_answered", answered_count)}/'
            f'{quality.get("scale_items_expected", item_n)}</span>'
            f'<span>有效信号：{" · ".join(available_signal_labels) or "暂无"}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if not quality.get("scale_complete", scale_complete):
            st.warning("量表尚未完成，当前风险仅供预览；保存按钮将在全部作答后启用。")

        gauge_col, factor_col = st.columns([0.46, 0.54], gap="large")
        with gauge_col:
            st.plotly_chart(
                risk_gauge(prob),
                width="stretch",
                config={"displayModeBar": False},
            )
        with factor_col:
            st.markdown("#### 风险构成")
            scale_level_cn = SCALE_LEVEL_LABELS.get(result.get("scale_level"), result.get("scale_level"))
            factor_items = [
                ("语言风险", float(result["text_risk"]), "#0f766e"),
                ("量表风险", float(result["scale_risk"]), "#b7863e"),
                ("背景 / 共病", float(result["context_risk"]), "#55788a"),
            ]
            if mpdd_risk is not None:
                factor_items.append(("MPDD 多模态", float(mpdd_risk), "#8a6b4f"))
            if result.get("expression_risk") is not None:
                factor_items.append(
                    ("表情 / 行为", float(result["expression_risk"]), "#9c6b73")
                )
            for label, value, color in factor_items:
                st.markdown(
                    f'<div class="factor-row"><span class="factor-label">{label}</span>'
                    f'<span class="factor-value">{value:.0%}</span>'
                    f'<span class="factor-bar"><i style="width:{value:.1%};background:{color};"></i></span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            if result.get("text_risk_note"):
                st.caption(str(result["text_risk_note"]))
            st.markdown(
                f'<div class="scale-score-inline"><span>量表得分</span>'
                f'<strong>{result["scale_score"]}</strong>'
                f'<span>{scale_level_cn}</span></div>',
                unsafe_allow_html=True,
            )
            with st.expander("查看详细判断依据", expanded=False):
                fusion_mode_cn = "已学习融合权重" if result.get("fusion_mode") == "learned" else "文献先验权重"
                st.caption(f"当前融合方式：{fusion_mode_cn}")
                text_method_cn = (
                    "规则 + LLM 线索" if result.get("text_method") == "rule_llm" else "规则词典"
                )
                st.caption(f"语言评分方式：{text_method_cn}")
                if result.get("fusion_weights"):
                    weight_text = "，".join(
                        f"{k} {v:+.3f}" for k, v in result["fusion_weights"].items()
                    )
                    st.caption(f"权重/系数：{weight_text}")
                if result.get("language_cues"):
                    cue_text = "、".join(
                        f"{c['cue']}（{c['confidence']:.0%}）"
                        for c in result["language_cues"]
                    )
                    st.markdown(f"**语言线索：** {cue_text}")
                if result.get("llm_summary"):
                    st.markdown("**大模型摘要**")
                    st.markdown(result["llm_summary"])
                else:
                    st.markdown("**当前判断依据**")
                    st.markdown(
                        "- 对话中的负面表达、睡眠/兴趣/躯体线索\n"
                        "- 量表作答对应的风险分\n"
                        "- 年龄、性别、婚姻与慢性病共病\n"
                        "- 表情/行为风险摘要"
                    )
            report_md = assessment_report_markdown(
                active_user,
                demographics,
                result,
                scale_key,
                user_messages,
                st.session_state.safety_alert,
            )
            record = {
                "scale_name": scale_key,
                "scale_score": result["scale_score"],
                "scale_level": result.get("scale_level"),
                "depression_probability": result["depression_probability"],
                "risk_level": result["risk_level"],
                "text_risk": result["text_risk"],
                "scale_risk": result["scale_risk"],
                "context_risk": result["context_risk"],
                "expression_risk": result.get("expression_risk"),
                "mpdd_risk": result.get("mpdd_risk"),
                "fusion_mode": result.get("fusion_mode"),
                "language_cues": result.get("language_cues"),
                "demographics": demographics,
                "transcript": user_messages,
                "storage_consent": True,
                "consent_recorded_at": datetime.now(timezone.utc).isoformat(),
            }
            signature = json.dumps(
                {
                    "scale": scale_key,
                    "answers": answers,
                    "demographics": demographics,
                    "transcript": user_messages,
                    "expr_risk": expr_risk,
                    "mpdd_risk": mpdd_risk,
                    "cues": st.session_state.agent_cues,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        action_cols = st.columns(3 if active_user else 2)
        with action_cols[0]:
            if active_user:
                if st.button(
                    "保存到用户记录",
                    key="save_assessment",
                    width="stretch",
                    disabled=(
                        not storage_consent
                        or not quality.get("scale_complete", scale_complete)
                    ),
                ):
                    if persist_assessment(active_user, record, signature):
                        st.toast("已保存到用户记录")
                        st.rerun()
                    else:
                        st.toast("本次结果已保存，无需重复保存")
        with action_cols[1 if active_user else 0]:
            st.download_button(
                "导出评估报告",
                data=report_md.encode("utf-8"),
                file_name=f"depression_risk_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown",
                width="stretch",
                key="export_risk_report",
            )
        speech_summary = (
            f"本次评估的抑郁风险概率为{prob:.0%}，风险等级为{level_text}。"
            "该结果仅用于科研筛查与风险提示，不替代临床诊断。"
        )
        with action_cols[2 if active_user else 1]:
            if st.button("朗读结果", key="speak_result", width="stretch"):
                speak_text(speech_summary)
        if active_user:
            if st.button(
                "保存并查看记录",
                key="save_and_view_records",
                width="stretch",
                disabled=(
                    not storage_consent
                    or not quality.get("scale_complete", scale_complete)
                ),
            ):
                persist_assessment(active_user, record, signature)
                st.session_state.selected_user_id = active_user["id"]
                st.session_state.active_user_id = active_user["id"]
                navigate_to("用户记录")
        st.caption(result["disclaimer"])


MODEL_LABELS = {
    "logistic": "逻辑回归",
    "random_forest": "随机森林",
    "xgboost": "梯度提升树",
}

METHOD_LABELS = {
    "none": "不处理",
    "smote": "合成少数类过采样",
    "smote_enn": "清理后采样",
    "smote_tomek": "清理后采样（Tomek）",
    "adasyn": "自适应合成采样",
    "oversample": "随机过采样",
    "undersample": "随机欠采样",
}

MODALITY_LABELS = {
    "face": "面部",
    "audio": "语音",
    "gait": "步态",
    "personality": "人格",
    "fusion": "融合",
}

METRIC_LABELS = {
    "accuracy": "准确率",
    "precision": "精确率",
    "recall": "召回率",
    "f1": "F1 分数",
    "auc": "曲线下面积",
    "balanced_accuracy": "平衡准确率",
    "sensitivity": "灵敏度",
    "specificity": "特异度",
    "pr_auc": "PR-AUC",
    "brier": "Brier 分数",
    "brier_uncalibrated": "校准前 Brier",
    "brier_calibrated": "校准后 Brier",
    "ece_uncalibrated": "校准前 ECE",
    "ece_calibrated": "校准后 ECE",
    "threshold": "阈值",
    "positive_rate": "预测阳性率",
    "f1_macro": "F1 宏平均",
    "mae": "MAE",
    "rmse": "RMSE",
    "r2": "R²",
    "phq_binary_accuracy": "PHQ 二分类准确率",
    "model": "模型",
    "resample_method": "采样方法",
    "modality": "模态",
}


def chinese_tabular_report(report: pd.DataFrame) -> pd.DataFrame:
    report = report.copy()
    if "model" in report.columns:
        report["model"] = report["model"].map(MODEL_LABELS).fillna(report["model"])
    return report.rename(columns=METRIC_LABELS)


def chinese_imbalance_report(report: pd.DataFrame) -> pd.DataFrame:
    report = report.copy()
    if "resample_method" in report.columns:
        report["resample_method"] = (
            report["resample_method"].map(METHOD_LABELS).fillna(report["resample_method"])
        )
    return report.rename(columns=METRIC_LABELS)


def chinese_multimodal_report(report: pd.DataFrame) -> pd.DataFrame:
    report = report.copy()
    if "modality" in report.columns:
        report["modality"] = report["modality"].map(MODALITY_LABELS).fillna(report["modality"])
    return report.rename(columns=METRIC_LABELS)


def chinese_subject_report(report: pd.DataFrame) -> pd.DataFrame:
    report = report.copy()
    if "modality" in report.columns:
        report["modality"] = report["modality"].map(MODALITY_LABELS).fillna(report["modality"])
    rename = {}
    for col in report.columns:
        suffix = ""
        base = col
        if col.endswith("_mean"):
            suffix = "均值"
            base = col[:-5]
        elif col.endswith("_std"):
            suffix = "±"
            base = col[:-4]
        label = METRIC_LABELS.get(base)
        if label:
            rename[col] = f"{label}{suffix}"
    return report.rename(columns=rename)


def chinese_advanced_report(report: pd.DataFrame) -> pd.DataFrame:
    report = report.copy()
    rename = {col: METRIC_LABELS[col] for col in report.columns if col in METRIC_LABELS}
    return report.rename(columns=rename)


def render_charls() -> None:
    render_page_intro(
        "养老调查数据与表格模型",
        "CHARLS · TABULAR EVIDENCE",
        "围绕人口学、共病、睡眠与健康背景构建表格基线，并保留时间外验证和个体纵向轨迹。",
    )
    if not backend.charls_exists():
        st.info("尚未生成养老调查标准表。点击下面按钮读取本机中国健康与养老追踪调查数据。")
        if st.button("生成养老调查标准表", type="primary"):
            with st.spinner("正在读取中国健康与养老追踪调查数据并构建标准表..."):
                backend.build_charls_dataset()
                st.cache_data.clear()
            st.rerun()
        return

    df = load_charls_cached()
    pos_rate = float(df["depression"].mean())
    st.markdown("#### 数据概览")
    cols = st.columns(5)
    cols[0].metric("样本量", f"{len(df):,}")
    cols[1].metric("特征数", len(df.columns) - 4)
    cols[2].metric("抑郁量表高风险率", f"{pos_rate:.1%}")
    cols[3].metric("平均年龄", f"{df['age'].mean():.1f} 岁")
    cols[4].metric("平均共病数", f"{df['comorbidity_count'].mean():.1f}")

    st.markdown("#### CHARLS 第五轮（2020）")
    wave5_summary = backend.charls_wave5_summary()
    if wave5_summary.get("ready"):
        wave5_cols = st.columns(4)
        wave5_cols[0].metric("第五轮样本", f"{wave5_summary['rows']:,}")
        wave5_cols[1].metric(
            "抑郁量表高风险率",
            f"{wave5_summary['positive_rate']:.1%}",
        )
        wave5_cols[2].metric("平均年龄", f"{wave5_summary['mean_age']:.1f} 岁")
        wave5_cols[3].metric(
            "平均共病数",
            f"{wave5_summary['mean_comorbidity']:.1f}",
        )
        wave5_imbalance = backend.load_csv(
            backend.CHARLS_WAVE5_IMBALANCE_REPORT
        )
        if wave5_imbalance is not None and not wave5_imbalance.empty:
            st.markdown("##### 合并后的不平衡处理对照")
            display_wave5_imbalance = chinese_imbalance_report(
                wave5_imbalance
            )
            st.dataframe(
                display_wave5_imbalance[
                    [
                        column
                        for column in [
                            "采样方法",
                            "曲线下面积",
                            "PR-AUC",
                            "F1 分数",
                            "平衡准确率",
                            "Brier 分数",
                        ]
                        if column in display_wave5_imbalance.columns
                    ]
                ],
                width="stretch",
                hide_index=True,
            )
    elif wave5_summary.get("raw_ready"):
        st.info("已找到本机 2020 年官方清洗数据，可以构建第五轮标准表。")
    else:
        st.caption("尚未找到 CHARLS 2020 年第五轮清洗数据。")
    if backend.charls_wave5_raw_exists():
        if st.button("构建 CHARLS 第五轮标准表", type="primary"):
            with st.spinner("正在读取 2020 年 Wave 5 并计算 CESD-10..."):
                backend.build_charls_wave5_dataset()
                st.cache_data.clear()
            st.rerun()

    st.markdown("#### CHARLS 第六轮（2021-2023）")
    wave6_summary = backend.charls_wave6_summary()
    if wave6_summary.get("ready"):
        wave6_cols = st.columns(5)
        wave6_cols[0].metric("第六轮样本", f"{wave6_summary['rows']:,}")
        wave6_cols[1].metric(
            "抑郁量表高风险率",
            f"{wave6_summary['positive_rate']:.1%}",
        )
        wave6_cols[2].metric("平均年龄", f"{wave6_summary['mean_age']:.1f} 岁")
        wave6_cols[3].metric(
            "覆盖年份",
            " / ".join(str(year) for year in wave6_summary["source_years"]),
        )
        known_rate = wave6_summary.get("comorbidity_known_rate")
        wave6_cols[4].metric(
            "慢病字段完整",
            f"{float(known_rate):.1%}" if known_rate is not None else "-",
        )
        onset_coverage = wave6_summary.get("onset_coverage") or {}
        well_covered = sum(
            float(value or 0) >= 0.8 for value in onset_coverage.values()
        )
        lower_coverage = [
            column.removeprefix("chronic_")
            for column, value in onset_coverage.items()
            if value is not None and float(value) < 0.5
        ]
        st.caption(
            "授权状态：2026-12-06 已获批，用于本项目学术研究。"
            f"16 类慢病中 {well_covered} 类的首次诊断年份覆盖率达到 80% 以上；"
            f"覆盖不足 50% 的字段：{', '.join(lower_coverage) or '无'}。"
            "未覆盖值保持缺失，不做推断填充。"
        )
        increment = wave6_summary.get("increment_report") or {}
        increment_summary = increment.get("summary") or {}
        if increment_summary:
            increment_cols = st.columns(2)
            for column, model_name, label in [
                (increment_cols[0], "logistic", "逻辑回归"),
                (increment_cols[1], "random_forest", "随机森林"),
            ]:
                item = (increment_summary.get(model_name) or {}).get("auc")
                if not item:
                    continue
                delta = item.get("delta_bootstrap_95ci") or [None, None]
                column.metric(
                    f"{label}固定 Wave 6 测试",
                    f"{item['before_mean']:.3f} → {item['after_mean']:.3f}",
                    help=(
                        f"加入其余 Wave 6 训练样本后的 ΔAUC "
                        f"{item['delta_mean']:+.4f}，95% CI "
                        f"{delta[0]:+.4f} 至 {delta[1]:+.4f}"
                    ),
                )
                column.caption(
                    f"ΔAUC {item['delta_mean']:+.4f}，95% CI "
                    f"{delta[0]:+.4f} 至 {delta[1]:+.4f}"
                )
            st.caption(
                "这是固定 Wave 6 受试者上的训练增量，训练与测试按受试者隔离。"
                "它支持将 Wave 6 作为候选训练数据，不代表跨波次分布漂移已经解决。"
            )
        calibration_summary = pd.DataFrame(
            wave6_summary.get("calibration_summary") or []
        )
        if not calibration_summary.empty:
            with st.expander("Wave 6 候选模型校准", expanded=False):
                selected_variants = calibration_summary[
                    calibration_summary["variant"].isin(
                        ["raw_0.5", "raw_f1", "sigmoid_f1", "isotonic_f1"]
                    )
                ].copy()
                display = selected_variants[
                    [
                        "model",
                        "variant",
                        "auc",
                        "brier",
                        "ece",
                        "mean_threshold",
                        "f1_fold_mean",
                    ]
                ].copy()
                display.columns = [
                    "模型",
                    "方案",
                    "AUC",
                    "Brier",
                    "ECE",
                    "平均阈值",
                    "F1 折均值",
                ]
                for column in ["AUC", "Brier", "ECE", "平均阈值", "F1 折均值"]:
                    display[column] = display[column].map(
                        lambda value: f"{float(value):.3f}"
                    )
                st.dataframe(
                    display,
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    "Sigmoid 校准显著改善 Brier 和 ECE，并保持排序指标基本不变。"
                    "当前优先候选为随机森林 + Sigmoid + 校准集选阈值，"
                    "但尚未替换线上主模型。"
                )
        onset_summary = pd.DataFrame(
            wave6_summary.get("onset_summary") or []
        )
        if not onset_summary.empty:
            with st.expander("精确发病时间特征验证", expanded=False):
                onset_display = onset_summary[
                    [
                        "baseline_id",
                        "n_features",
                        "auc",
                        "pr_auc",
                        "brier",
                        "f1",
                    ]
                ].copy()
                onset_display.columns = [
                    "编号",
                    "变量数",
                    "AUC",
                    "PR-AUC",
                    "Brier",
                    "F1",
                ]
                for column in ["AUC", "PR-AUC", "Brier", "F1"]:
                    onset_display[column] = onset_display[column].map(
                        lambda value: f"{float(value):.3f}"
                    )
                st.dataframe(
                    onset_display,
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    "DA016 首次诊断年龄/年份已完成独立验证。"
                    "加入摘要或疾病级发病时间特征未改善 Wave 6 预测，"
                    "因此当前不进入主模型，只保留为轨迹研究变量。"
                )
        temporal_trajectory = pd.DataFrame(
            wave6_summary.get("trajectory_temporal_summary") or []
        )
        if not temporal_trajectory.empty:
            wave6_rows = temporal_trajectory[
                temporal_trajectory["test_wave"] == 6
            ]
            if not wave6_rows.empty:
                with st.expander(
                    "Wave 1–5 向 Wave 6 的时间外验证",
                    expanded=False,
                ):
                    display = wave6_rows[
                        [
                            "baseline_id",
                            "n_features",
                            "auc",
                            "pr_auc",
                            "brier",
                            "f1",
                        ]
                    ].copy()
                    display.columns = [
                        "编号",
                        "变量数",
                        "AUC",
                        "PR-AUC",
                        "Brier",
                        "F1",
                    ]
                    for column in ["AUC", "PR-AUC", "Brier", "F1"]:
                        display[column] = display[column].map(
                            lambda value: f"{float(value):.3f}"
                        )
                    st.dataframe(
                        display,
                        width="stretch",
                        hide_index=True,
                    )
                    indexed = wave6_rows.set_index("baseline_id")
                    b3t_auc = (
                        float(indexed.loc["B3T", "auc"])
                        if "B3T" in indexed.index
                        else float("nan")
                    )
                    b4t_auc = (
                        float(indexed.loc["B4T", "auc"])
                        if "B4T" in indexed.index
                        else float("nan")
                    )
                    trajectory_comparisons = pd.DataFrame(
                        wave6_summary.get(
                            "trajectory_temporal_comparisons"
                        ) or []
                    )
                    temporal6 = trajectory_comparisons[
                        trajectory_comparisons["test_wave"] == 6
                    ]
                    comparisons_copy = "轨迹增量验证结果缺失。"
                    if not temporal6.empty:
                        b3t = temporal6[
                            (temporal6["reference"] == "B3")
                            & (temporal6["candidate"] == "B3T")
                        ]
                        b4t = temporal6[
                            (temporal6["reference"] == "B4")
                            & (temporal6["candidate"] == "B4T")
                        ]
                        pieces = []
                        if not b3t.empty:
                            row = b3t.iloc[0]
                            pieces.append(
                                f"B3T ΔAUC {float(row['auc_delta']):+.3f}"
                                f"（95% CI {float(row['auc_delta_ci_low']):+.3f}"
                                f" 至 {float(row['auc_delta_ci_high']):+.3f}）"
                            )
                        if not b4t.empty:
                            row = b4t.iloc[0]
                            pieces.append(
                                f"B4T ΔAUC {float(row['auc_delta']):+.3f}"
                                f"（95% CI {float(row['auc_delta_ci_low']):+.3f}"
                                f" 至 {float(row['auc_delta_ci_high']):+.3f}）"
                            )
                        comparisons_copy = "；".join(pieces)
                    st.info(
                        "Wave 6 时间外整体性能低于 Wave 5，但共病轨迹仍有正向增量："
                        f"{comparisons_copy}。B3T AUC {b3t_auc:.3f}，"
                        f"B4T AUC {b4t_auc:.3f}。"
                        "因此保留为候选外部验证结果，仍需更多独立队列确认。"
                    )
        drift_audit = wave6_summary.get("drift_audit") or {}
        drift_top = pd.DataFrame(drift_audit.get("top_20") or [])
        if not drift_top.empty:
            with st.expander("Wave 6 特征分布漂移", expanded=False):
                drift_display = drift_top.head(12)[
                    [
                        "feature",
                        "base_mean",
                        "wave6_mean",
                        "standardized_mean_difference",
                        "ks_statistic",
                    ]
                ].copy()
                drift_display.columns = [
                    "特征",
                    "Wave 1–5 均值",
                    "Wave 6 均值",
                    "标准化均值差",
                    "KS 统计量",
                ]
                for column in [
                    "Wave 1–5 均值",
                    "Wave 6 均值",
                    "标准化均值差",
                    "KS 统计量",
                ]:
                    drift_display[column] = drift_display[column].map(
                        lambda value: f"{float(value):.3f}"
                    )
                st.dataframe(
                    drift_display,
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    "最大漂移来自轨迹观察年限、近期新诊断、认知测验和慢病负担。"
                    "Wave 1–5 的综合活动受限分数在 Wave 6 没有同口径字段，"
                    "因此 Wave 6 仅保留室内行走困难，原 mobility_score 留空。"
                    "方向为描述性，不能单独解释为队列真实恶化或模型失效。"
                )
        wave6_df = load_charls_wave6_cached()
        st.dataframe(
            wave6_df.head(20),
            width="stretch",
            hide_index=True,
        )
    elif wave6_summary.get("docs_ready"):
        st.info(
            "第六轮已获授权。用户手册、问卷和编码册已通过官网 MD5 校验。"
            "原始 Stata 数据放入 "
            "`data/charls/wave6/raw/2021`、`2022`、`2023` 即可构建。"
        )
    else:
        st.caption("尚未准备 CHARLS 第六轮公开文档与原始数据。")
    if backend.charls_wave6_raw_exists():
        if st.button("构建 CHARLS 第六轮标准表", type="primary"):
            with st.spinner("正在合并 2021-2023 三年文件并计算 CESD-10..."):
                backend.build_charls_wave6_dataset()
                st.cache_data.clear()
            st.rerun()

    plot_col, prev_col = st.columns(2, gap="large")
    with plot_col:
        fig_age = px.histogram(
            df,
            x="age",
            color="depression",
            barmode="overlay",
            nbins=20,
            opacity=0.72,
            color_discrete_map={0: "#64748b", 1: "#ef4444"},
            labels={"age": "年龄", "count": "样本数", "depression": "抑郁高风险"},
        )
        fig_age.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_age, width="stretch")

    with prev_col:
        chronic_cols = [c for c in df.columns if c.startswith("chronic_")]
        prev = df[chronic_cols].mean().sort_values(ascending=False) * 100
        fig_prev = px.bar(
            prev,
            orientation="h",
            color=prev.values,
            color_continuous_scale=["#dbeafe", "#3b82f6", "#7c3aed"],
            labels={"index": "慢性病", "value": "患病率 (%)"},
        )
        fig_prev.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
        st.plotly_chart(fig_prev, width="stretch")

    st.markdown("#### 表格模型结果")
    if st.session_state.get("tabular_report") is None:
        st.session_state.tabular_report = backend.load_csv(backend.MODEL_REPORT)
    report = st.session_state.tabular_report
    if report is not None and not report.empty:
        display_report = chinese_tabular_report(report)
        st.dataframe(display_report, width="stretch", hide_index=True)
        fig_model = px.bar(
            display_report,
            x="模型",
            y=["曲线下面积", "F1 分数"],
            barmode="group",
            color_discrete_map={"曲线下面积": "#2563eb", "F1 分数": "#f59e0b"},
            labels={"value": "分数", "variable": "指标", "模型": "模型"},
        )
        fig_model.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_model, width="stretch")
    else:
        st.info("还没有表格基线结果。")

    st.markdown("#### 操作")
    op_cols = st.columns(2)
    with op_cols[0]:
        if st.button("重新生成养老调查表", width="stretch"):
            with st.spinner("正在重建标准表..."):
                backend.build_charls_dataset()
                st.cache_data.clear()
            st.rerun()
    with op_cols[1]:
        if st.button("重新训练基线（SMOTE-Tomek）", type="primary", width="stretch"):
            with st.spinner("正在训练逻辑回归、随机森林、梯度提升树..."):
                st.session_state.tabular_report = backend.train_tabular_baseline("smote_tomek")
            st.rerun()

    st.markdown("---")
    st.markdown("#### 时间外验证")
    st.caption("只用早期波次训练、用之后波次做验证，更接近“预测未来抑郁风险”而不是同一时期分类。")
    temporal_cols = st.columns(2)
    with temporal_cols[0]:
        if st.button("运行时间外验证（前波次 → 后波次）", type="primary", width="stretch"):
            with st.spinner("正在按波次划分训练集和测试集并训练三类模型..."):
                st.session_state.temporal_report = backend.train_charls_temporal("smote_tomek")
            st.rerun()
    with temporal_cols[1]:
        st.caption("例如：Wave 1-3 训练 → Wave 4 验证；系统会对每个后续波次都生成一条时间外结果。")

    if st.session_state.get("temporal_report") is None:
        st.session_state.temporal_report = backend.charls_temporal_report()
    temporal_report = st.session_state.temporal_report
    if temporal_report is not None and not temporal_report.empty:
        display_temporal = chinese_tabular_report(temporal_report)
        if "test_wave" in display_temporal.columns:
            display_temporal = display_temporal.rename(columns={"test_wave": "验证波次"})
            display_temporal["验证波次"] = display_temporal["验证波次"].astype(int)
        if "train_rows" in display_temporal.columns:
            display_temporal = display_temporal.rename(columns={"train_rows": "训练样本", "test_rows": "验证样本"})
        st.dataframe(display_temporal, width="stretch", hide_index=True)
        fig_temporal = px.bar(
            display_temporal,
            x="验证波次",
            y=["曲线下面积", "F1 分数"],
            color="模型",
            barmode="group",
            labels={"value": "分数", "variable": "指标"},
        )
        fig_temporal.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_temporal, width="stretch")
    else:
        st.info("还没有时间外验证结果。")

    st.markdown("---")
    st.markdown("#### 个体纵向轨迹")
    st.caption("用同一人的上一波次特征预测当前波次抑郁，并按人分组切分，避免多波次信息泄漏。")
    long_cols = st.columns(2)
    with long_cols[0]:
        if st.button("运行个体纵向轨迹（上一波次 → 当前）", type="primary", width="stretch"):
            with st.spinner("正在构造滞后特征并按人切分训练..."):
                st.session_state.longitudinal_report = backend.train_charls_longitudinal(
                    "smote_tomek"
                )
            st.rerun()
    with long_cols[1]:
        st.caption("特征包含上一波次年龄、共病、睡眠、自评健康、认知和 CESD 分。")

    if st.session_state.get("longitudinal_report") is None:
        st.session_state.longitudinal_report = backend.charls_longitudinal_report()
    long_report = st.session_state.longitudinal_report
    if long_report is not None and not long_report.empty:
        display_long = chinese_tabular_report(long_report)
        rename_map = {
            "split": "切分方式",
            "train_ids": "训练人数",
            "test_ids": "验证人数",
            "train_rows": "训练样本",
            "test_rows": "验证样本",
        }
        display_long = display_long.rename(columns=rename_map)
        st.dataframe(display_long, width="stretch", hide_index=True)
        fig_long = px.bar(
            display_long,
            x="模型",
            y=["曲线下面积", "F1 分数"],
            barmode="group",
            color_discrete_map={"曲线下面积": "#2563eb", "F1 分数": "#f59e0b"},
            labels={"value": "分数", "variable": "指标"},
        )
        fig_long.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_long, width="stretch")
    else:
        st.info("还没有个体纵向轨迹结果。")

    st.markdown("---")
    st.markdown("#### 可解释性、校准与分层")
    research = backend.research_reports()
    feature_imp = research.get("charls_feature_importance")
    if feature_imp:
        st.markdown("**特征重要性（置换 + 逻辑系数）**")
        st.dataframe(pd.DataFrame(feature_imp).head(15), width="stretch", hide_index=True)
    cal_curve = research.get("charls_calibration_curve")
    if cal_curve:
        st.markdown("**校准可靠性曲线**")
        cal_df = pd.DataFrame(cal_curve)
        fig_cal = px.line(
            cal_df,
            x="predicted_freq",
            y="observed_freq",
            markers=True,
            labels={"predicted_freq": "预测频率", "observed_freq": "实际频率"},
        )
        fig_cal.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(color="#dc2626", dash="dash"),
                name="理想校准线",
            )
        )
        fig_cal.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_cal, width="stretch")
    decision_curve = research.get("charls_decision_curve")
    if decision_curve:
        st.markdown("**决策曲线（净获益）**")
        dca_df = pd.DataFrame(decision_curve)
        fig_dca = px.line(
            dca_df,
            x="threshold",
            y=["net_benefit", "treat_all_benefit"],
            labels={"value": "净获益", "threshold": "阈值", "variable": "策略"},
            color_discrete_map={"net_benefit": "#2563eb", "treat_all_benefit": "#64748b"},
        )
        fig_dca.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_dca, width="stretch")
    bootstrap_ci = research.get("charls_bootstrap_ci")
    if bootstrap_ci:
        st.caption(
            f"AUC {bootstrap_ci['auc_point']:.3f} (95% CI "
            f"{bootstrap_ci['auc_ci'][0]:.3f}-{bootstrap_ci['auc_ci'][1]:.3f}) · "
            f"Brier {bootstrap_ci['brier_point']:.3f} (95% CI "
            f"{bootstrap_ci['brier_ci'][0]:.3f}-{bootstrap_ci['brier_ci'][1]:.3f})"
        )
    subgroup = research.get("charls_subgroup")
    if subgroup:
        st.markdown("**年龄/性别/共病分层报告**")
        st.dataframe(pd.DataFrame(subgroup), width="stretch", hide_index=True)


@st.cache_data(show_spinner=False)
def load_charls_cached() -> pd.DataFrame:
    return backend.load_charls()


@st.cache_data(show_spinner=False)
def load_charls_wave6_cached() -> pd.DataFrame:
    return pd.read_csv(backend.CHARLS_WAVE6_CSV)


def render_imbalance() -> None:
    render_page_intro(
        "类别不平衡方法对比",
        "BALANCE · METHOD COMPARISON",
        "同一组梯度提升树参数下，比较不处理、合成少数类过采样、清理后采样、自适应合成采样、过采样和欠采样。",
    )
    if st.session_state.get("imbalance_report") is None:
        st.session_state.imbalance_report = backend.load_csv(backend.IMBALANCE_REPORT)
    report = st.session_state.imbalance_report
    if report is not None and not report.empty:
        display_report = chinese_imbalance_report(report)
        st.dataframe(display_report, width="stretch", hide_index=True)
        fig = px.bar(
            display_report,
            x="采样方法",
            y=["曲线下面积", "F1 分数"],
            barmode="group",
            color_discrete_map={"曲线下面积": "#2563eb", "F1 分数": "#f59e0b"},
            labels={"value": "分数", "variable": "指标", "采样方法": "方法"},
        )
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("还没有不平衡对比结果。")

    if st.button("运行不平衡方法对比", type="primary"):
        with st.spinner("正在训练 6 组梯度提升树对比实验..."):
            st.session_state.imbalance_report = backend.run_imbalance_comparison()
        st.rerun()


def render_fusion() -> None:
    render_page_intro(
        "融合权重校准",
        "FUSION · PROBABILITY CALIBRATION",
        "使用对话、量表、背景与可用行为信号训练逻辑回归融合模型；未校准时保留文献先验权重。",
    )

    status = backend.fusion_status()
    if status.get("ready"):
        calibrated_text = "，概率已做 Isotonic 校准" if status.get("calibrated") else ""
        st.success(f"已训练融合模型{calibrated_text}，风险评估将优先使用学习权重。")
        variants = status.get("variants", {})
        for name, variant in variants.items():
            label = "含 MPDD" if name == "with_mpdd" else "无 MPDD"
            st.markdown(f"**{label}**")
            st.dataframe(
                pd.DataFrame([variant.get("coefficients", {})]),
                width="stretch",
                hide_index=True,
            )
            st.caption(f"阈值：{variant.get('threshold', 0.5):.3f}")
    else:
        st.info("当前使用文献先验权重，训练后可自动切换为数据学习权重。")

    components = backend.fusion_components()
    if components:
        st.markdown("#### 真实组件学习")
        context = components.get("context")
        if context:
            st.markdown("**背景/共病组件（CHARLS 真实校准）**")
            st.caption(
                f"截距 {context['intercept']:.3f} · 系数 {context['coefficient']:.3f} · "
                f"AUC {context['auc']:.3f} · F1 {context['f1']:.3f} · Brier {context['brier']:.3f}"
            )
        mpdd_text = components.get("mpdd_text")
        if mpdd_text:
            st.markdown("**MPDD 描述文本信号**")
            st.caption(
                f"AUC {mpdd_text['mean_auc']:.3f} ± {mpdd_text['auc_std']:.3f} · "
                f"F1 {mpdd_text['mean_f1']:.3f}"
            )
        if not context and not mpdd_text:
            st.caption("尚未生成真实组件学习结果。")

    research = backend.research_reports()
    mpdd_struct = research.get("mpdd_structured_text")
    if mpdd_struct:
        st.markdown("#### MPDD 结构化文本特征")
        st.json(mpdd_struct)
    mpdd_cal = research.get("mpdd_calibration_dca")
    if mpdd_cal:
        st.markdown("#### MPDD 校准与决策曲线（holdout）")
        for name, pipeline in mpdd_cal.get("pipelines", {}).items():
            st.caption(
                f"{name}：AUC {pipeline['auc']:.3f} · Brier {pipeline['brier']:.3f}"
            )
        st.caption(
            f"固定 holdout：训练 {mpdd_cal.get('tune_subjects')} 人 / 测试 "
            f"{mpdd_cal.get('test_subjects')} 人"
        )
    fusion_rows = research.get("fusion_training_rows")
    if fusion_rows is not None:
        st.caption(f"已积累融合训练数据行数：{fusion_rows}")

    uploaded = st.file_uploader("上传融合训练数据 CSV", type=["csv"], key="fusion_csv")
    if uploaded is not None:
        df = pd.read_csv(io.BytesIO(uploaded.getvalue()))
        st.dataframe(df.head(20), width="stretch")
        label_col = "depression" if "depression" in df.columns else "label"
        if st.button("训练融合模型", type="primary"):
            with st.spinner("正在训练逻辑回归融合模型..."):
                resp = backend.train_fusion(df.to_dict(orient="records"), label_col=label_col)
                st.session_state.fusion_report = pd.DataFrame(resp.get("report", []))
            st.rerun()

    if st.session_state.get("fusion_report") is None:
        st.session_state.fusion_report = backend.fusion_report()
    report = st.session_state.fusion_report
    if report is not None and not report.empty:
        st.markdown("#### 融合模型报告")
        display = report.copy()
        if "variant" in display.columns:
            display["variant"] = (
                display["variant"]
                .map({"no_mpdd": "无 MPDD", "with_mpdd": "含 MPDD"})
                .fillna(display["variant"])
            )
        st.dataframe(chinese_imbalance_report(display), width="stretch", hide_index=True)

        curve = backend.fusion_calibration_curve()
        if curve is not None and not curve.empty:
            st.markdown("#### 校准可靠性曲线")
            curve["阶段"] = curve["stage"].map({"raw": "校准前", "calibrated": "校准后"})
            fig_cal = px.line(
                curve,
                x="bin_mid",
                y="observed_freq",
                color="阶段",
                markers=True,
                labels={
                    "bin_mid": "预测概率分箱",
                    "observed_freq": "实际阳性率",
                    "阶段": "阶段",
                },
                color_discrete_map={"校准前": "#64748b", "校准后": "#2563eb"},
            )
            fig_cal.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    line=dict(color="#dc2626", dash="dash"),
                    name="理想校准线",
                )
            )
            fig_cal.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig_cal, width="stretch")


def render_data_cache() -> None:
    render_page_intro(
        "数据存储优化",
        "CACHE · LOCAL PIPELINE",
        "宽表特征按模态缓存为 Parquet，减少读取时间与磁盘占用；训练逻辑和评估切分保持不变。",
    )
    status = backend.mpdd_cache_status()

    cols = st.columns(4)
    cols[0].metric("原始 .npy", human_bytes(status.get("raw_npy_bytes", 0)))
    cols[1].metric("特征 CSV", human_bytes(status.get("utterance_csv_bytes", 0)))
    cols[2].metric("Parquet 缓存", human_bytes(status.get("parquet_bytes", 0)))
    raw = float(status.get("raw_npy_bytes") or 0)
    parquet = float(status.get("parquet_bytes") or 0)
    ratio = (1 - parquet / raw) if raw > 0 else 0
    cols[3].metric("相对原始节省", f"{ratio:.0%}")

    if status.get("parquet_ready"):
        st.success("紧凑缓存已生成，多模态训练会自动优先读取 Parquet；未生成时自动回退 CSV。")
    else:
        st.info("还没有紧凑缓存，点击下面按钮生成。")

    if st.button("生成紧凑特征缓存", type="primary"):
        with st.spinner("正在转换特征表、写入分模态 Parquet 和 manifest..."):
            backend.build_mpdd_cache()
        st.rerun()

    if status.get("manifest_fresh"):
        st.caption("manifest 已是最新，重复构建会跳过未变化的原始文件。")
    else:
        st.caption("manifest 尚未生成或原始文件有变化，首次构建会扫描一次 .npy 目录。")


def render_jobs() -> None:
    render_page_intro(
        "后台任务",
        "JOBS · ASYNC OPERATIONS",
        "长任务异步执行，可查看进度、取消或等待完成，不再阻塞当前页面。",
    )
    task_labels = {
        "tabular_train": "表格基线训练",
        "tabular_temporal": "表格时间外验证",
        "tabular_longitudinal": "表格纵向轨迹",
        "tabular_synthetic": "表格模拟组训练",
        "imbalance": "不平衡方法对比",
        "cmdc_train": "CMDC 外部验证训练",
        "cmdc_advanced": "CMDC 稳健性分析",
        "cmdc_holdout": "CMDC 锁定留出验证",
        "modma_audit": "MODMA 数据审计",
        "modma_audio": "MODMA 语音基线",
        "modma_transfer": "MODMA→MPDD 迁移验证",
        "mpdd_build": "MPDD 特征构建",
        "mpdd_augmentation": "MPDD 片段增强",
        "synthetic_generate": "生成模拟数据",
        "real_profile": "真实数据画像",
        "fusion_optimize": "融合优化",
        "incremental_validation": "理论基线与模态消融",
    }
    task = st.selectbox(
        "任务",
        list(task_labels.keys()),
        format_func=lambda t: task_labels[t],
    )
    if st.button("提交任务", type="primary"):
        resp = backend.submit_job(task)
        if "job_id" in resp:
            if resp.get("deduplicated"):
                st.toast("相同任务正在运行，已定位到现有任务")
                st.info(f"复用运行中的任务：{resp['job_id']}")
            else:
                st.toast("任务已提交", icon="✅")
                st.success(f"已提交：{resp['job_id']}")
            st.rerun()
        else:
            st.toast("提交失败", icon="⚠️")
            st.error(resp.get("error", "提交失败"))
    if st.button("刷新任务状态"):
        st.rerun()

    @st.fragment(run_every=5)
    def jobs_panel():
        jobs = backend.list_jobs()
        if jobs:
            st.markdown("#### 最近任务（每 5 秒自动刷新）")
            status_labels = {
                "running": "运行中",
                "done": "已完成",
                "error": "失败",
                "cancelled": "已取消",
                "timeout": "已超时",
            }
            for job in jobs:
                row_cols = st.columns([0.18, 0.14, 0.12, 0.30, 0.26])
                row_cols[0].write(
                    task_labels.get(job.get("task", ""), job.get("task", ""))
                )
                row_cols[1].write(
                    status_labels.get(job.get("status", ""), job.get("status", ""))
                )
                row_cols[2].write(f"{float(job.get('progress', 0)) * 100:.0f}%")
                elapsed = float(job.get("elapsed_seconds", 0) or 0)
                row_cols[3].write(
                    f"{job.get('stage', '')} · {elapsed:.0f} 秒"
                )
                if job.get("status") == "running":
                    if row_cols[4].button(
                        "取消",
                        key=f"cancel_{job['id']}",
                        width="stretch",
                    ):
                        backend.cancel_job(job["id"])
                        st.rerun()
                else:
                    row_cols[4].write(job.get("error") or "")
            st.divider()
        else:
            st.info("还没有后台任务。")

    jobs_panel()


def render_synthetic() -> None:
    render_page_intro(
        "模拟数据",
        "SYNTHETIC · TRAIN-ONLY CONTROLS",
        "模拟组由真实数据的主题与特征元素重组生成，只用于训练参数；真实数据保留为验证与测试来源。",
    )
    st.markdown("#### 真实数据特征分析")
    profile = backend.real_profile_status()
    if profile.get("ready"):
        tab = profile.get("tabular", {})
        mm = profile.get("multimodal", {})
        dia = profile.get("dialogue", {})
        cols = st.columns(4)
        cols[0].metric("表格样本", tab.get("rows", 0))
        cols[1].metric("高风险率", f"{float(tab.get('positive_rate', 0)):.1%}")
        cols[2].metric("缺失率", f"{float(tab.get('missing_rate', 0)):.1%}")
        cols[3].metric("对话语句", dia.get("sentences", 0))
        st.caption(
            "多模态 PCA 前 10 维累计方差："
            + "；".join(
                f"{name} {float(profile['multimodal'][name]['pca_cumulative_variance'][-1] * 100):.0f}%"
                for name in ["face", "audio", "gait", "personality"]
                if profile.get("multimodal", {}).get(name, {}).get("pca_cumulative_variance")
            )
        )
    else:
        st.info("还没有真实数据特征分析，点击下方按钮生成。")
    if st.button("生成真实数据特征分析"):
        with st.spinner("正在分析表格分布、多模态 PCA 和对话主题..."):
            backend.generate_real_profile()
        st.rerun()

    st.markdown("#### 多模态模拟组 v3（层次化 + 联合潜空间）")
    v3 = backend.synthetic_v3_status()
    if v3.get("ready") and v3.get("validation"):
        val = v3["validation"]
        if val.get("feasible"):
            st.success("通过分布验证门槛，可用于训练侧实验。")
        else:
            st.warning("未通过分布验证门槛，不建议作为训练参数。")
        st.json(val.get("gates", {}))
        if v3.get("grid") is not None:
            st.markdown("**网格搜索（边际校准 + 验证门槛）**")
            st.dataframe(pd.DataFrame(v3["grid"]), width="stretch", hide_index=True)
        if v3.get("best_params"):
            st.caption(f"最优参数：{v3['best_params']}")
        v3_report = PROJECT_ROOT / "output" / "synthetic_v3_subject_report.csv"
        if v3_report.exists():
            st.dataframe(pd.read_csv(v3_report), width="stretch", hide_index=True)
    else:
        st.info("尚未运行 v3，点击下方按钮生成并对比。")
    if st.button("运行 v3 层次化模拟组并对比", type="primary"):
        with st.spinner("正在生成合成被试、验证分布并跑 subject-aware 对比..."):
            backend.run_synthetic_v3()
        st.rerun()
    if st.button("运行 v3 网格搜索（边际校准 + 最优参数）", type="primary"):
        with st.spinner("正在网格搜索参数并验证分布，完成后跑最优 subject-aware 对比..."):
            backend.run_synthetic_v3_grid()
        st.rerun()

    st.markdown("#### 片段级增强（新方向）")
    st.caption(
        "不再生成新被试，而是在真实片段上做被试内小噪声复制，保留真实分布与被试结构。"
    )
    if v3.get("augmentation_ready"):
        st.success("片段级增强数据已生成")
        aug_report = v3.get("augmentation_report")
        if aug_report:
            st.dataframe(pd.DataFrame(aug_report), width="stretch", hide_index=True)
        gait_grid = v3.get("gait_augmentation_grid")
        if gait_grid:
            st.markdown("**gait 分模态噪声网格**")
            st.dataframe(pd.DataFrame(gait_grid), width="stretch", hide_index=True)
        tuning_grid = v3.get("augmentation_tuning_grid")
        if tuning_grid:
            st.markdown("**科学调参：调参集 subject-aware 网格**")
            st.dataframe(pd.DataFrame(tuning_grid), width="stretch", hide_index=True)
        if v3.get("augmentation_best_params"):
            st.caption(f"最优参数（仅在调参集选择）：{v3['augmentation_best_params']}")
        final_report = v3.get("augmentation_final_report")
        if final_report:
            st.markdown("**最终测试集报告（未见过的受试者）**")
            st.dataframe(pd.DataFrame(final_report), width="stretch", hide_index=True)
        repeated_summary = v3.get("repeated_holdout_summary")
        if repeated_summary:
            st.markdown("**重复 holdout 汇总（5 次 80/20）**")
            st.dataframe(pd.DataFrame(repeated_summary), width="stretch", hide_index=True)
    else:
        st.info("尚未运行片段级增强实验。")
    if st.button("运行片段级增强实验", type="primary"):
        with st.spinner("正在生成增强片段、验证分布并跑 subject-aware 对比..."):
            backend.run_segment_augmentation()
        st.rerun()
    if st.button("运行科学调参 + 最终测试集验证", type="primary"):
        with st.spinner("正在调参集搜索、最终测试集评估，避免参数泄漏..."):
            backend.run_augmentation_optimization()
        st.rerun()
    if st.button("运行重复 holdout（5 次 80/20）", type="primary"):
        with st.spinner("正在用固定参数重复 5 次受试者切分评估..."):
            backend.run_repeated_holdout()
        st.rerun()

    st.markdown("#### 训练协议：模拟组训练 + 真实组验证")
    tabular_syn_report = backend.load_csv(
        PROJECT_ROOT / "output" / "tabular_synthetic_report.csv"
    )
    if tabular_syn_report is not None and not tabular_syn_report.empty:
        st.dataframe(chinese_tabular_report(tabular_syn_report), width="stretch", hide_index=True)
    if st.button("表格：模拟组训练 + 真实组验证", type="primary"):
        with st.spinner("正在用表格模拟组训练、真实受试者 holdout 评估..."):
            backend.train_tabular_synthetic()
        st.rerun()
    st.caption(
        "多模态片段级增强实验即多模态版协议；真实组只用于验证和评估，不参与训练。"
    )
    ab_history = backend.research_reports().get("ab_history")
    if ab_history:
        st.markdown("#### A/B 回归检查历史")
        st.dataframe(pd.DataFrame(ab_history), width="stretch", hide_index=True)

    status = backend.synthetic_status()
    if status.get("ready"):
        st.success("模拟组已生成")
        dialogue = status.get("dialogue", {})
        tabular = status.get("tabular", {})
        multimodal = status.get("multimodal", {})
        cols = st.columns(3)
        cols[0].metric("对话样本", dialogue.get("rows", 0))
        cols[1].metric("表格样本", tabular.get("rows", 0))
        cols[2].metric("多模态样本", multimodal.get("rows", 0))
        st.markdown("#### 样本分布")
        st.json(dialogue.get("risk_counts", {}))
        st.caption(
            f"表格模拟组阳性率 {float(tabular.get('positive_rate', 0)):.1%} · "
            f"多模态模拟组阳性率 {float(multimodal.get('positive_rate', 0)):.1%}"
        )
        dialogue_csv = Path(status.get("dialogue", {}).get("path", ""))
        if dialogue_csv.exists():
            st.markdown("#### 对话样本预览")
            st.dataframe(pd.read_csv(dialogue_csv).head(5), width="stretch", hide_index=True)
        dialogue_val = status.get("dialogue_validation")
        if dialogue_val and dialogue_val.get("ready"):
            st.markdown("#### 对话模拟组验证")
            if dialogue_val.get("feasible"):
                st.success("通过对话分布与风险标签一致性验证。")
            else:
                st.warning("未通过对话验证门槛。")
            st.json(dialogue_val.get("metrics", {}))
        if st.button("验证对话模拟组"):
            with st.spinner("正在计算对话分布一致性与风险标签一致性..."):
                backend.validate_dialogue_samples()
            st.rerun()

        comparison_v2 = PROJECT_ROOT / "output" / "synthetic_comparison_v2_report.csv"
        comparison_path = (
            comparison_v2
            if comparison_v2.exists()
            else PROJECT_ROOT / "output" / "synthetic_comparison_report.csv"
        )
        if comparison_path.exists():
            comparison = pd.read_csv(comparison_path)
            display = comparison.copy()
            display["训练数据"] = display["source"].map(
                {"real": "真实组", "synthetic": "模拟组"}
            )
            rename = {
                "model": "模型",
                "auc": "曲线下面积",
                "f1": "F1 分数",
                "threshold": "阈值",
                "positive_rate": "预测阳性率",
            }
            display = display.rename(columns=rename)
            st.markdown("#### 历史：真实组 vs 旧版聚合式模拟组")
            st.caption(
                "这里展示的是旧版聚合式多模态模拟组（v1/v2）回溯对比；"
                "两种训练方式都在同一批真实保留数据上评估。当前正式推荐方向为下方片段级增强。"
            )
            st.dataframe(display, width="stretch", hide_index=True)
            st.markdown(
                "**历史结论：** 表格模拟组与真实组差距很小（AUC 约 0.82 vs 0.84），"
                "可以作为训练参数；旧版聚合式多模态模拟组曾出现人格模态 AUC 1.0 等"
                "虚高信号，未通过训练可行性验证，仅保留为实验探索。"
            )
            st.markdown("#### 当前可行性结论")
            if dialogue_val and dialogue_val.get("feasible"):
                st.success("**对话模拟组**：通过分布与风险标签一致性验证，可作为 Agent/文本训练参数。")
            if tabular.get("positive_rate") is not None:
                st.success(
                    "**表格模拟组**：已追平真实组样本量，训练对比与真实组接近，可作为训练参数。"
                )
            if v3.get("validation") and v3["validation"].get("feasible"):
                st.info(
                    "**多模态 v3 聚合式模拟**：分布验证门槛已通过，但 subject-aware 训练对比"
                    "仍弱于真实组，暂不作为正式训练参数，保留为实验探索。"
                )
            if v3.get("augmentation_ready") and v3.get("augmentation_final_report"):
                st.success(
                    "**多模态片段级增强**：最终测试集与重复 holdout 均通过，可作为独立训练参数。"
                )
    else:
        st.info("尚未生成模拟数据，点击下面按钮生成。")

    if st.button("生成模拟数据", type="primary"):
        with st.spinner("正在生成对话、表格、多模态模拟组..."):
            backend.generate_synthetic()
        st.rerun()

    with st.expander("删除模拟数据", expanded=False):
        st.warning("删除后模拟组文件会被移除，不会影响真实数据和已有模型。")
        if st.checkbox("确认删除模拟数据"):
            if st.button("删除模拟数据", type="primary"):
                backend.delete_synthetic()
                st.rerun()

    st.markdown("#### 使用边界")
    st.markdown(
        "- 模拟组仅用于训练侧实验，不会混入真实训练集\n"
        "- 模型效果必须用真实保留数据评估\n"
        "- 生成报告记录样本量、阳性率和所用方法，便于论文复现\n"
        "- 旧版聚合式多模态模拟组仅作实验探索，正式训练参数采用通过验证的片段级增强"
    )


def render_mpdd_dataset() -> None:
    st.markdown("#### MPDD 多模态抑郁检测")
    action_cols = st.columns(2)
    with action_cols[0]:
        if st.button("从本地 MPDD 原始特征构建数据表", type="primary", width="stretch"):
            with st.spinner("正在扫描 Train/Test 特征并聚合成表..."):
                backend.build_mpdd_dataset()
                st.cache_data.clear()
            st.rerun()
    with action_cols[1]:
        st.caption("首次构建会读取 data/mpdd 下的官方 .npy 特征，之后可直接训练多模态模型。")

    uploaded = st.file_uploader("上传已合并的多模态特征数据表（可选）", type=["csv"])
    if uploaded is not None:
        st.session_state.mpdd_df = pd.read_csv(io.BytesIO(uploaded.getvalue()))
        Path(backend.MPDD_CSV).parent.mkdir(parents=True, exist_ok=True)
        st.session_state.mpdd_df.to_csv(backend.MPDD_CSV, index=False, encoding="utf-8-sig")

    if backend.mpdd_exists():
        mpdd_path = backend.MPDD_UPLOAD_CSV if backend.MPDD_UPLOAD_CSV.exists() else backend.MPDD_CSV
        df = pd.read_csv(mpdd_path)
        st.session_state.mpdd_df = df

    df = st.session_state.mpdd_df
    if df is None:
        st.info(
            "本机还没有多模态特征表。数据包已放入 data/mpdd 后，点击“从本地 MPDD 原始特征构建数据表”即可，"
            "也可以直接上传已合并的数据表。"
        )
        return

    st.markdown("#### 数据概览")
    cols = st.columns(4)
    cols[0].metric("样本量", len(df))
    cols[1].metric("特征数", len(df.columns))
    subject_df = (
        df.drop_duplicates("subject_id") if "subject_id" in df.columns else df
    )
    official = pd.to_numeric(subject_df.get("label2"), errors="coerce")
    if official is not None:
        cols[2].metric("官方标签覆盖", f"{official.notna().sum()} / {len(subject_df)}")
        cols[3].metric("官方二分类阳性率", f"{official.mean():.1%}")

    prefixes = []
    for prefix, label in [
        ("face", "面部"),
        ("audio", "语音"),
        ("gait", "步态"),
        ("personality", "人格"),
    ]:
        count = sum(c.startswith(prefix + "_") for c in df.columns)
        if count:
            prefixes.append(f"{label}（{count} 维）")
    st.markdown(
        "**检测到的模态：** " + "、".join(prefixes)
        if prefixes
        else "**未检测到面部/语音/步态/人格特征列**"
    )

    score_col = "phq9_score" if "phq9_score" in df.columns else "hamd_score"
    if score_col in df.columns:
        fig_hamd = px.histogram(
            df,
            x=score_col,
            nbins=24,
            color_discrete_sequence=["#7c3aed"],
            labels={score_col: "PHQ-9 量表总分", "count": "样本数"},
        )
        fig_hamd.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis_title="PHQ-9 量表总分",
            yaxis_title="样本数",
        )
        st.plotly_chart(fig_hamd, width="stretch")
    if official is not None and score_col in subject_df.columns:
        threshold_positive = pd.to_numeric(
            subject_df[score_col], errors="coerce"
        ) >= 8
        disagreement = int(
            (
                official.notna()
                & (official.astype(float) != threshold_positive.astype(float))
            ).sum()
        )
        st.caption(
            "二分类训练优先使用官方 label2；PHQ-9 ≥8 仅在官方标签缺失时回退。"
            f"当前有 {disagreement} 名受试者的两种口径不一致。"
        )

    if st.session_state.get("multimodal_report") is None:
        st.session_state.multimodal_report = backend.load_csv(backend.MULTIMODAL_REPORT)
    report = st.session_state.multimodal_report
    if report is not None and not report.empty:
        display_report = chinese_multimodal_report(report)
        st.dataframe(display_report, width="stretch", hide_index=True)
        fig_mm = px.bar(
            display_report,
            x="模态",
            y=["曲线下面积", "F1 分数"],
            barmode="group",
            color_discrete_map={"曲线下面积": "#2563eb", "F1 分数": "#f59e0b"},
            labels={"value": "分数", "variable": "指标", "模态": "模态"},
        )
        fig_mm.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_mm, width="stretch")

    if st.button("训练多模态基线（后期融合）", type="primary"):
        with st.spinner("正在训练各单模态模型与概率融合..."):
            st.session_state.multimodal_report = backend.train_multimodal(df)
        st.rerun()

    st.markdown("---")
    st.markdown("#### 改进版：被试级 utterance 基线")
    st.caption(
        "先把每名受试者的片段特征做均值聚合，再用 PCA + 强正则化逻辑回归建模；"
        "按受试者分组做 5×5 重复交叉验证，阈值固定为 0.5，不使用评估折调参。"
    )
    subj_action_cols = st.columns(2)
    with subj_action_cols[0]:
        if st.button("构建 utterance 特征表", width="stretch"):
            with st.spinner("正在把每个音频/视频/步态片段转成一行..."):
                backend.build_mpdd_utterance_dataset()
                st.cache_data.clear()
            st.rerun()
    with subj_action_cols[1]:
        if st.button("训练受试者级正则化基线", type="primary", width="stretch"):
            with st.spinner("正在做分组重复交叉验证并训练推理管线..."):
                st.session_state.multimodal_subject_report = backend.train_mpdd_subject()
            st.rerun()

    if st.session_state.get("multimodal_subject_report") is None:
        st.session_state.multimodal_subject_report = backend.load_csv(
            backend.MULTIMODAL_SUBJECT_REPORT
        )
    subj_report = st.session_state.multimodal_subject_report
    if subj_report is not None and not subj_report.empty:
        display_subject = chinese_subject_report(subj_report)
        st.dataframe(display_subject, width="stretch", hide_index=True)
        fig_subj = px.bar(
            display_subject,
            x="模态",
            y=["曲线下面积均值", "F1 分数均值"],
            barmode="group",
            color_discrete_map={"曲线下面积均值": "#2563eb", "F1 分数均值": "#f59e0b"},
            labels={"value": "分数", "variable": "指标", "模态": "模态"},
        )
        fig_subj.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_subj, width="stretch")
    else:
        st.info("还没有被试级基线结果，先构建 utterance 特征表，再点击训练。")

    label_comparison = backend.load_csv(backend.MPDD_LABEL_COMPARISON_REPORT)
    if label_comparison is not None and not label_comparison.empty:
        st.markdown("#### 标签口径复核")
        comparison_fusion = label_comparison[
            label_comparison["modality"] == "fusion"
        ].copy()
        comparison_fusion["标签口径"] = comparison_fusion[
            "label_protocol"
        ].map(
            {
                "official_label2": "官方 label2（正式）",
                "legacy_phq9_ge_8": "旧 PHQ-9 ≥8（仅对照）",
            }
        )
        display_comparison = comparison_fusion[
            [
                "标签口径",
                "accuracy_mean",
                "f1_mean",
                "auc_mean",
                "pr_auc_mean",
                "brier_mean",
            ]
        ].rename(
            columns={
                "accuracy_mean": "准确率",
                "f1_mean": "F1",
                "auc_mean": "AUC",
                "pr_auc_mean": "PR-AUC",
                "brier_mean": "Brier",
            }
        )
        for column in ["准确率", "F1", "AUC", "PR-AUC", "Brier"]:
            display_comparison[column] = display_comparison[column].map(
                lambda value: f"{float(value):.3f}"
            )
        st.dataframe(display_comparison, width="stretch", hide_index=True)
        st.caption(
            "两行使用相同受试者、PCA 维度、模型和阈值，仅标签不同。"
            "旧 PHQ-9 阈值只用于解释历史差异，不作为正式评测口径。"
        )

    st.markdown("---")
    st.markdown("#### 三分类与 PHQ-9 回归")
    advanced_cols = st.columns(2)
    with advanced_cols[0]:
        if st.button("训练三分类 / 回归评估", type="primary", width="stretch"):
            with st.spinner("正在做 label3 三分类和 PHQ-9 回归的被试级交叉验证..."):
                st.session_state.mpdd_advanced_reports = backend.train_mpdd_advanced()
            st.rerun()
    with advanced_cols[1]:
        st.caption("使用同一套受试者级聚合特征和分组切分，不重复使用测试集。")

    advanced = st.session_state.mpdd_advanced_reports
    if advanced:
        label3 = advanced.get("label3")
        phq9 = advanced.get("phq9")
        if label3 is not None and not label3.empty:
            st.markdown("**label3 三分类**")
            st.dataframe(chinese_advanced_report(label3), width="stretch", hide_index=True)
        if phq9 is not None and not phq9.empty:
            st.markdown("**PHQ-9 回归**")
            st.dataframe(chinese_advanced_report(phq9), width="stretch", hide_index=True)
    else:
        st.info("还没有三分类/回归结果。")

    st.markdown("---")
    st.markdown("#### 单被试推理与测试集导出")
    inf_file = st.file_uploader(
        "上传被试 utterance 特征 CSV（需包含 subject_id），不传则使用本地测试集",
        type=["csv"],
        key="subject_upload",
    )
    inference_df = None
    if inf_file is not None:
        inference_df = pd.read_csv(io.BytesIO(inf_file.getvalue()))
    elif Path(backend.MPDD_UTTERANCE_CSV).exists():
        inference_df = pd.read_csv(backend.MPDD_UTTERANCE_CSV)

    if inference_df is not None and not inference_df.empty:
        subject_col = "subject_id" if "subject_id" in inference_df.columns else inference_df.columns[0]
        subjects = sorted(inference_df[subject_col].astype(str).unique())
        selected = st.selectbox("选择被试", subjects)
        if st.button("运行推理", type="primary"):
            with st.spinner("正在调用被试级推理管线..."):
                try:
                    result = backend.predict_mpdd_subjects(
                        inference_df[inference_df[subject_col].astype(str) == selected]
                    )
                    st.session_state.mpdd_inference_result = result
                    if not result.empty:
                        st.session_state.mpdd_inference_risk = float(
                            result.iloc[0].get("calibrated_prob", result.iloc[0]["fusion_prob"])
                        )
                except Exception as exc:
                    st.warning(f"推理失败：{exc}")
            st.rerun()

    if st.button("导出全部测试集预测"):
        with st.spinner("正在生成 output/mpdd_test_predictions.csv..."):
            st.session_state.mpdd_inference_result = backend.export_mpdd_test_predictions()
        st.rerun()

    inference_result = st.session_state.mpdd_inference_result
    if inference_result is not None and not inference_result.empty:
        st.markdown("**推理结果**")
        risk_map = {"low": "低风险", "medium": "中风险", "high": "高风险"}
        if "risk_level" in inference_result.columns:
            inference_result["风险等级"] = inference_result["risk_level"].map(risk_map).fillna(inference_result["risk_level"])
        st.dataframe(inference_result, width="stretch", hide_index=True)
        if "calibrated_prob" in inference_result.columns:
            st.metric("校准后抑郁风险概率", f"{inference_result.iloc[0]['calibrated_prob']:.0%}")
        csv_bytes = inference_result.to_csv(index=False, encoding="utf-8-sig").encode("utf-8")
        st.download_button(
            "下载预测结果 CSV",
            data=csv_bytes,
            file_name="mpdd_subject_predictions.csv",
            mime="text/csv",
        )


def render_cmdc_external() -> None:
    st.markdown("#### CMDC 中文多模态访谈")
    st.caption(
        "用于中文访谈文本、语音和面部信号的外部验证。"
        "该数据是混合成人样本，不是老年专属队列，不进入当前老年风险主评分。"
    )
    summary = backend.cmdc_summary()
    if not summary.get("ready"):
        st.info(
            "CMDC 原始数据保持在外部的加密压缩包中。本项目只生成本地去标识化的"
            "受试者级数值特征表，不复制音频、转写文本或归档密码。"
        )
        with st.form("cmdc_build_form", clear_on_submit=True):
            archive_password = st.text_input(
                "CMDC 归档密码",
                type="password",
                help="仅用于本次本地读取，不写入项目、日志或数据库。",
            )
            submitted = st.form_submit_button(
                "构建 CMDC 受试者级特征表",
                type="primary",
            )
        if submitted:
            if not archive_password:
                st.warning("请输入归档密码")
            else:
                try:
                    with st.spinner("正在读取加密归档并聚合 78 名受试者..."):
                        backend.build_cmdc_dataset(archive_password)
                        st.cache_data.clear()
                except Exception as exc:
                    st.error(f"CMDC 构建失败：{exc}")
                else:
                    st.rerun()
        st.markdown("#### 使用边界")
        st.markdown(
            "- 仅限非商业学术研究，禁止再分发原始文件或转交密码\n"
            "- 原始访谈含声音和转写，必须留在受控目录\n"
            "- 当前数据没有结构化年龄、性别、共病和量表分数\n"
            "- 只能用于外部验证、领域适配或预训练，不能冒充老年主队列"
        )
        return

    metrics = st.columns(5)
    metrics[0].metric("受试者", int(summary.get("rows", 0)))
    metrics[1].metric(
        "健康对照 / MDD",
        f"{int(summary.get('hc_subjects', 0))} / {int(summary.get('mdd_subjects', 0))}",
    )
    metrics[2].metric(
        "全模态完整病例",
        int(summary.get("complete_multimodal_subjects", 0)),
    )
    metrics[3].metric(
        "每人问题数",
        int(summary.get("questions_per_subject", 12)),
    )
    metrics[4].metric("访谈音频", f"{float(summary.get('audio_hours', 0)):.1f} 小时")

    st.warning(
        "适用边界：CMDC 为混合成人样本，不能代表中国老年人；"
        "当前仅作为中文多模态外部验证数据。"
    )
    benchmark_meta = summary.get("benchmark") or {}
    fingerprint = str(benchmark_meta.get("dataset_fingerprint") or "")
    if fingerprint:
        st.caption(
            f"数据指纹：{fingerprint[:12]}…{fingerprint[-8:]} · "
            f"特征模式 v{benchmark_meta.get('schema_version', '-')} · "
            f"{benchmark_meta.get('evaluation_protocol_id', '评估协议')}"
        )

    modality_rows = []
    for key, meta in (summary.get("modalities") or {}).items():
        modality_rows.append(
            {
                "模态": meta.get("label", key),
                "覆盖人数": int(meta.get("subjects", 0)),
                "覆盖率": float(meta.get("coverage", 0)),
                "特征列": int(meta.get("columns", 0)),
            }
        )
    if modality_rows:
        modality_df = pd.DataFrame(modality_rows)
        left, right = st.columns([1.05, 1.95], gap="large")
        with left:
            st.markdown("#### 模态覆盖")
            display_modalities = modality_df.copy()
            display_modalities["覆盖率"] = display_modalities["覆盖率"].map(
                lambda value: f"{value:.1%}"
            )
            st.dataframe(
                display_modalities,
                width="stretch",
                hide_index=True,
            )
        with right:
            coverage_fig = px.bar(
                modality_df,
                x="模态",
                y="覆盖人数",
                color="模态",
                text="覆盖人数",
                color_discrete_sequence=["#2563eb", "#0f766e", "#f59e0b", "#dc2626"],
                labels={"模态": "", "覆盖人数": "受试者人数"},
            )
            coverage_fig.update_layout(
                height=285,
                margin=dict(l=10, r=10, t=20, b=10),
                showlegend=False,
            )
            st.plotly_chart(coverage_fig, width="stretch")

    st.markdown("#### 受试者级外部验证")
    st.caption(
        "严格按 subject_id 聚合；每位受试者只出现一次；"
        "重复分层 K 折训练和验证，避免把同一人的 12 句话拆到两边。"
    )
    report, benchmark = backend.cmdc_report()
    action_cols = st.columns([1.15, 2.85], gap="large")
    with action_cols[0]:
        repeats = st.slider(
            "重复次数",
            min_value=3,
            max_value=30,
            value=10,
            key="cmdc_repeats",
        )
        if st.button(
            "训练 CMDC 外部验证模型",
            type="primary",
            width="stretch",
        ):
            try:
                with st.spinner("正在执行受试者级重复交叉验证..."):
                    benchmark = backend.train_cmdc_models(repeats=repeats)
                    report, benchmark = backend.cmdc_report()
                    st.cache_data.clear()
            except Exception as exc:
                st.error(f"CMDC 训练失败：{exc}")
            else:
                st.rerun()
    with action_cols[1]:
        primary = benchmark.get("primary_result") or {}
        if primary:
            primary_cols = st.columns(4)
            primary_cols[0].metric(
                "主模型 AUC",
                f"{float(primary.get('auc_mean', 0)):.3f}",
            )
            primary_cols[1].metric(
                "PR-AUC",
                f"{float(primary.get('pr_auc_mean', 0)):.3f}",
            )
            primary_cols[2].metric(
                "灵敏度",
                f"{float(primary.get('sensitivity_mean', 0)):.3f}",
            )
            primary_cols[3].metric(
                "特异度",
                f"{float(primary.get('specificity_mean', 0)):.3f}",
            )
            st.caption(
                str(benchmark.get("evidence_boundary") or "")
            )
        else:
            st.info("尚未训练 CMDC 外部验证模型。")

    if report is not None and not report.empty:
        variant_labels = {
            "text": "文本",
            "acoustic": "openSMILE 声学",
            "audio": "语音融合",
            "visual": "面部视觉",
            "text+audio_deep+acoustic": "文本＋语音",
            "text+visual+audio_deep+acoustic": "全模态完整病例",
        }
        display_report = report.copy()
        display_report["方案"] = (
            display_report["variant"].map(variant_labels).fillna(display_report["variant"])
        )
        display_report = display_report.rename(
            columns={
                "subjects": "受试者",
                "hc_subjects": "HC",
                "mdd_subjects": "MDD",
                "features": "特征数",
                "auc_mean": "AUC",
                "auc_std": "AUC 波动",
                "pr_auc_mean": "PR-AUC",
                "balanced_accuracy_mean": "平衡准确率",
                "sensitivity_mean": "灵敏度",
                "specificity_mean": "特异度",
                "f1_mean": "F1",
                "brier_mean": "Brier",
            }
        )
        visible_columns = [
            column
            for column in [
                "方案",
                "受试者",
                "HC",
                "MDD",
                "特征数",
                "AUC",
                "AUC 波动",
                "PR-AUC",
                "平衡准确率",
                "灵敏度",
                "特异度",
                "F1",
                "Brier",
            ]
            if column in display_report.columns
        ]
        st.dataframe(
            display_report[visible_columns],
            width="stretch",
            hide_index=True,
        )
        plot_df = display_report.dropna(subset=["AUC"])
        auc_fig = px.bar(
            plot_df,
            x="方案",
            y=["AUC", "PR-AUC"],
            barmode="group",
            color_discrete_map={"AUC": "#2563eb", "PR-AUC": "#f59e0b"},
            labels={"value": "分数", "variable": "指标", "方案": ""},
        )
        auc_fig.update_layout(
            height=330,
            margin=dict(l=10, r=10, t=25, b=10),
            legend_title_text="",
        )
        st.plotly_chart(auc_fig, width="stretch")
        st.download_button(
            "下载 CMDC 评估报告",
            data=report.to_csv(index=False, encoding="utf-8-sig").encode("utf-8"),
            file_name="cmdc_external_validation_report.csv",
            mime="text/csv",
        )

    st.markdown("#### 稳健性与多模态提升验证")
    advanced = summary.get("advanced") or {}
    if advanced.get("ready"):
        bootstrap = advanced.get("primary_bootstrap_ci") or {}
        auc_ci = bootstrap.get("auc") or {}
        adv_metric_cols = st.columns(4)
        adv_metric_cols[0].metric(
            "AUC 95% CI",
            f"{float(auc_ci.get('ci_low', 0)):.3f}-"
            f"{float(auc_ci.get('ci_high', 0)):.3f}",
        )
        adv_metric_cols[1].metric(
            "最佳嵌套模型",
            str(advanced.get("best_nested_model") or "-"),
        )
        missing_compare = advanced.get("missing_modality_comparison") or {}
        adv_metric_cols[2].metric(
            "动态融合 AUC 差",
            f"{float(missing_compare.get('auc_difference', 0)):+.3f}",
        )
        adv_metric_cols[3].metric(
            "Bootstrap",
            f"{int(advanced.get('bootstrap_iterations', 0))} 次",
        )

        advance_tabs = st.tabs(
            ["同受试者配对", "缺失模态", "模型比较", "校准与决策"]
        )
        with advance_tabs[0]:
            paired = backend.load_csv(backend.CMDC_PAIRED_REPORT)
            if paired is not None and not paired.empty:
                display = paired.rename(
                    columns={
                        "group": "分组",
                        "subjects": "受试者",
                        "model_a": "比较模型",
                        "model_b": "基准模型",
                        "auc_a": "AUC A",
                        "auc_b": "AUC B",
                        "auc_difference": "AUC 差值",
                        "ci_low": "差值 CI 下限",
                        "ci_high": "差值 CI 上限",
                        "positive_bootstrap_rate": "Bootstrap 正向率",
                        "paired_repeat_mean_auc_difference": "重复折平均差值",
                        "paired_t_p_value": "配对 p 值",
                    }
                )
                st.dataframe(display, width="stretch", hide_index=True)
        with advance_tabs[1]:
            missing = backend.load_csv(backend.CMDC_MISSING_MODALITY_REPORT)
            if missing is not None and not missing.empty:
                st.dataframe(missing, width="stretch", hide_index=True)
        with advance_tabs[2]:
            model_compare = backend.load_csv(backend.CMDC_MODEL_COMPARISON_REPORT)
            if model_compare is not None and not model_compare.empty:
                st.dataframe(model_compare, width="stretch", hide_index=True)
        with advance_tabs[3]:
            calibration = backend.load_csv(backend.CMDC_CALIBRATION_CURVE)
            decision_curve = backend.load_csv(backend.CMDC_DECISION_CURVE)
            if calibration is not None and not calibration.empty:
                cal_fig = px.line(
                    calibration,
                    x="predicted_frequency",
                    y="observed_frequency",
                    markers=True,
                    labels={
                        "predicted_frequency": "预测概率",
                        "observed_frequency": "实际阳性率",
                    },
                )
                cal_fig.add_trace(
                    go.Scatter(
                        x=[0, 1],
                        y=[0, 1],
                        mode="lines",
                        line=dict(color="#dc2626", dash="dash"),
                        name="理想校准线",
                    )
                )
                cal_fig.update_layout(
                    height=320,
                    margin=dict(l=10, r=10, t=25, b=10),
                )
                st.plotly_chart(cal_fig, width="stretch")
            if decision_curve is not None and not decision_curve.empty:
                dca_fig = px.line(
                    decision_curve,
                    x="threshold",
                    y=[
                        "net_benefit",
                        "treat_all_net_benefit",
                        "treat_none_net_benefit",
                    ],
                    labels={"threshold": "阈值", "value": "净获益", "variable": "策略"},
                )
                dca_fig.update_layout(
                    height=320,
                    margin=dict(l=10, r=10, t=25, b=10),
                )
                st.plotly_chart(dca_fig, width="stretch")
        st.caption(
            "这些分析用于提高结果可信度和选择一个可部署的简单模型；"
            "重复交叉验证与 Bootstrap 仍不能替代独立外部测试集。"
        )
    else:
        st.info("尚未运行同受试者配对、缺失模态、模型比较和校准分析。")

    if st.button(
        "运行稳健性与多模态提升验证",
        type="primary",
        width="stretch",
    ):
        try:
            with st.spinner("正在运行配对 Bootstrap、缺失模态和嵌套模型比较..."):
                backend.run_cmdc_advanced(
                    repeats=5,
                    model_repeats=3,
                    bootstrap_iterations=500,
                )
                st.cache_data.clear()
        except Exception as exc:
            st.error(f"稳健性分析失败：{exc}")
        else:
            st.rerun()

    st.markdown("#### 锁定留出集验证")
    holdout = summary.get("holdout") or {}
    st.caption(
        "固定随机种子按受试者分层划分 80% 训练、20% 测试；"
        "分类阈值只在训练集内选择，测试集不参与调参。"
    )
    if holdout.get("ready"):
        holdout_metrics = holdout.get("holdout_metrics") or {}
        locked = holdout_metrics.get("locked_threshold") or {}
        default = holdout_metrics.get("default_threshold") or {}
        locked_sensitivity_ci = locked.get("sensitivity_exact_ci") or {}
        locked_specificity_ci = locked.get("specificity_exact_ci") or {}
        holdout_ci = (holdout.get("holdout_bootstrap_ci") or {}).get("auc") or {}
        holdout_cols = st.columns(4)
        holdout_cols[0].metric(
            "留出 AUC",
            f"{float(holdout_metrics.get('auc', 0)):.3f}",
            help=(
                f"95% CI {float(holdout_ci.get('ci_low', 0)):.3f}-"
                f"{float(holdout_ci.get('ci_high', 0)):.3f}"
            ),
        )
        holdout_cols[1].metric(
            "锁定阈值",
            f"{float(holdout.get('locked_threshold', 0)):.3f}",
        )
        holdout_cols[2].metric(
            "留出灵敏度",
            f"{float(locked.get('sensitivity', 0)):.3f}",
            help=(
                "精确 95% CI "
                f"{float(locked_sensitivity_ci.get('ci_low', 0)):.3f}-"
                f"{float(locked_sensitivity_ci.get('ci_high', 0)):.3f}"
            ),
        )
        holdout_cols[3].metric(
            "留出特异度",
            f"{float(locked.get('specificity', 0)):.3f}",
            help=(
                "精确 95% CI "
                f"{float(locked_specificity_ci.get('ci_low', 0)):.3f}-"
                f"{float(locked_specificity_ci.get('ci_high', 0)):.3f}"
            ),
        )
        boundary_cols = st.columns(3)
        boundary_cols[0].metric(
            "训练 / 测试受试者",
            f"{int(holdout.get('train_subjects', 0))} / {int(holdout.get('test_subjects', 0))}",
        )
        boundary_cols[1].metric(
            "测试集 HC / MDD",
            f"{int(holdout.get('test_hc', 0))} / {int(holdout.get('test_mdd', 0))}",
        )
        boundary_cols[2].metric(
            "默认阈值准确率",
            (
                f"{float(default.get('balanced_accuracy', 0)):.3f}"
                if default
                else "-"
            ),
            help="默认阈值 0.50 下的平衡准确率，仅用于对照。",
        )
        holdout_table = pd.DataFrame(
            [
                {
                    "评估集": "锁定测试集",
                    "受试者": int(holdout.get("test_subjects", 0)),
                    "AUC": round(float(holdout_metrics.get("auc", 0)), 4),
                    "PR-AUC": round(float(holdout_metrics.get("pr_auc", 0)), 4),
                    "灵敏度": round(float(locked.get("sensitivity", 0)), 4),
                    "灵敏度精确 95% CI": (
                        f"{float(locked_sensitivity_ci.get('ci_low', 0)):.3f}-"
                        f"{float(locked_sensitivity_ci.get('ci_high', 0)):.3f}"
                    ),
                    "特异度": round(float(locked.get("specificity", 0)), 4),
                    "特异度精确 95% CI": (
                        f"{float(locked_specificity_ci.get('ci_low', 0)):.3f}-"
                        f"{float(locked_specificity_ci.get('ci_high', 0)):.3f}"
                    ),
                    "平衡准确率": round(
                        float(locked.get("balanced_accuracy", 0)),
                        4,
                    ),
                    "Brier": round(float(holdout_metrics.get("brier", 0)), 4),
                }
            ]
        )
        st.dataframe(holdout_table, width="stretch", hide_index=True)
        st.warning(str(holdout.get("evidence_boundary") or ""))
        st.warning(str(holdout.get("small_sample_warning") or ""))
    else:
        st.info(
            "尚未运行锁定留出验证。该结果只检验固定流程，"
            "不能替代老年多中心外部测试。"
        )

    if st.button(
        "运行锁定留出验证",
        type="primary",
        width="stretch",
        key="cmdc_holdout_run",
    ):
        try:
            with st.spinner("正在固定受试者划分、训练阈值并一次性评估测试集..."):
                backend.run_cmdc_holdout(
                    repeats=10,
                    bootstrap_iterations=1000,
                )
                st.cache_data.clear()
        except Exception as exc:
            st.error(f"锁定留出验证失败：{exc}")
        else:
            st.rerun()

    with st.expander("重新构建特征表", expanded=False):
        st.caption("重建只替换本地数值特征和评估报告，不会把原始文件复制进项目。")
        with st.form("cmdc_rebuild_form", clear_on_submit=True):
            rebuild_password = st.text_input(
                "CMDC 归档密码",
                type="password",
                key="cmdc_rebuild_password",
            )
            rebuild = st.form_submit_button("重新构建")
        if rebuild:
            if not rebuild_password:
                st.warning("请输入归档密码")
            else:
                try:
                    with st.spinner("正在重新读取 CMDC 加密归档..."):
                        backend.build_cmdc_dataset(rebuild_password)
                        st.cache_data.clear()
                except Exception as exc:
                    st.error(f"CMDC 构建失败：{exc}")
                else:
                    st.rerun()

    st.markdown("#### 引用与合规")
    st.markdown(
        "论文：`10.1109/TAFFC.2022.3181210`  \n"
        "数据集：`10.21227/jng1-rn06`  \n"
        "仅限非商业学术研究；禁止再分发原始数据、公开受试者音频或转交归档密码。"
    )


def render_modma_auxiliary() -> None:
    st.markdown("#### MODMA 辅助语音")
    st.warning(
        "MODMA 为 18–55 岁临床 MDD/健康对照数据，不是老年专属队列。"
        "只用于跨年龄段预训练、迁移和鲁棒性研究，不进入当前老年主评分。"
    )
    st.caption(
        "当前流程：下载后结构审计 → 受试者级语音基线 → MODMA→MPDD 目标域迁移验证。"
    )
    action_cols = st.columns(3)
    with action_cols[0]:
        if st.button(
            "重新审计数据",
            key="run_modma_audit",
            width="stretch",
        ):
            with st.spinner("正在核对受试者、WAV、标签和文件头..."):
                result = backend.run_modma_audit()
            if result:
                st.session_state.modma_flash = "MODMA 数据审计已更新"
            else:
                st.error("审计失败，请检查 data/modma/ 与元数据文件")
            st.rerun()
    with action_cols[1]:
        if st.button(
            "训练语音基线",
            key="run_modma_audio",
            type="primary",
            width="stretch",
        ):
            with st.spinner("正在提取声学特征并执行 5×5 受试者分组验证..."):
                result = backend.run_modma_audio_baseline()
            if result:
                st.session_state.modma_flash = "MODMA 语音基线已更新"
            else:
                st.error("语音基线运行失败")
            st.rerun()
    with action_cols[2]:
        if st.button(
            "运行 MPDD 迁移",
            key="run_modma_transfer",
            width="stretch",
        ):
            with st.spinner("正在固定 MPDD 受试者切分上比较预训练与迁移..."):
                result = backend.run_modma_transfer()
            if result:
                st.session_state.modma_flash = "MODMA→MPDD 迁移验证已更新"
            else:
                st.error("迁移实验失败")
            st.rerun()
    flash = st.session_state.pop("modma_flash", None)
    if flash:
        st.success(flash)

    summary = backend.modma_summary()
    audit = summary.get("audit") or {}
    audio = audit.get("audio") or {}
    metadata = audit.get("metadata") or {}
    baseline = summary.get("baseline") or {}
    transfer_meta = summary.get("transfer_meta") or {}
    metric_cols = st.columns(5)
    metric_cols[0].metric(
        "受试者",
        audio.get("subject_directories", 0),
    )
    metric_cols[1].metric(
        "可读语音",
        audio.get("actual_wav_files", 0),
    )
    metric_cols[2].metric(
        "年龄范围",
        f"{int(metadata.get('age_min', 0))}–{int(metadata.get('age_max', 0))}",
    )
    metric_cols[3].metric(
        "源内 AUC",
        f"{float(baseline.get('auc_mean', 0)):.3f}"
        if baseline
        else "待运行",
    )
    transfer_delta = transfer_meta.get("best_transfer_auc_delta")
    metric_cols[4].metric(
        "最佳迁移 ΔAUC",
        f"{float(transfer_delta):+.4f}" if transfer_delta is not None else "待验证",
    )

    st.markdown("#### 数据完整性")
    if audit:
        completeness = pd.DataFrame(
            [
                {
                    "项目": "受试者目录",
                    "结果": str(audio.get("subject_directories", 0)),
                    "状态": "完整",
                },
                {
                    "项目": "WAV 文件",
                    "结果": (
                        f"{audio.get('actual_wav_files', 0)}/"
                        f"{audio.get('expected_wav_files', 0)}"
                    ),
                    "状态": "数量完整",
                },
                {
                    "项目": "可读取文件",
                    "结果": (
                        str(
                            int(audio.get("actual_wav_files", 0))
                            - int(audio.get("unreadable_wav_files", 0))
                        )
                    ),
                    "状态": "51 人完整",
                },
                {
                    "项目": "标签",
                    "结果": (
                        f"MDD {metadata.get('group_counts', {}).get('MDD', 0)} / "
                        f"HC {metadata.get('group_counts', {}).get('HC', 0)}"
                    ),
                    "状态": "已匹配",
                },
            ]
        )
        st.dataframe(completeness, width="stretch", hide_index=True)
        unreadable = audio.get("unreadable_files") or []
        if unreadable:
            st.warning(
                "检测到 5 个源文件头不是 RIFF/WAVE。云端文件大小与本地一致，"
                "已标记异常，未静默删除或替换。"
            )
            st.dataframe(
                pd.DataFrame(unreadable),
                width="stretch",
                hide_index=True,
            )
    else:
        st.info("尚未生成 MODMA 数据审计。")

    st.markdown("#### 源内语音基线")
    if baseline:
        baseline_table = pd.DataFrame(
            [
                {
                    "AUC": baseline.get("auc_mean"),
                    "PR-AUC": baseline.get("pr_auc_mean"),
                    "平衡准确率": baseline.get("balanced_accuracy_mean"),
                    "F1": baseline.get("f1_mean"),
                    "Brier": baseline.get("brier_mean"),
                    "ECE": baseline.get("ece_mean"),
                }
            ]
        )
        for column in baseline_table.columns:
            baseline_table[column] = baseline_table[column].map(
                lambda value: f"{float(value):.3f}"
            )
        st.dataframe(baseline_table, width="stretch", hide_index=True)
        st.caption(
            "52 名受试者、1,503 段可读语音；MFCC、能量和频谱特征；"
            "按 subject_id 执行 5 折重复 5 次。"
        )
    else:
        st.info("尚未训练 MODMA 源内语音基线。")

    st.markdown("#### MODMA→MPDD 目标域迁移")
    transfer_summary = pd.DataFrame(summary.get("transfer_summary") or [])
    if not transfer_summary.empty:
        st.dataframe(
            transfer_summary.rename(
                columns={
                    "condition": "条件",
                    "auc_mean": "AUC 均值",
                    "auc_std": "AUC 标准差",
                    "pr_auc_mean": "PR-AUC",
                    "brier_mean": "Brier",
                    "ece_mean": "ECE",
                    "f1_mean": "F1",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        comparison = pd.DataFrame(
            (backend.research_reports().get("modma_transfer_comparisons") or [])
        )
        if not comparison.empty:
            display = comparison.rename(
                columns={
                    "condition": "迁移条件",
                    "auc_delta_mean": "ΔAUC",
                    "auc_delta_ci_low": "ΔAUC CI 下限",
                    "auc_delta_ci_high": "ΔAUC CI 上限",
                    "brier_delta_mean": "ΔBrier",
                }
            )
            numeric_columns = [
                "ΔAUC",
                "ΔAUC CI 下限",
                "ΔAUC CI 上限",
                "ΔBrier",
            ]
            for column in numeric_columns:
                display[column] = display[column].map(
                    lambda value: f"{float(value):+.4f}"
                )
            st.dataframe(display, width="stretch", hide_index=True)
        if transfer_meta.get("recommended_for_main_model"):
            st.success("迁移结果达到预设增量门槛，可进入下一轮独立复核。")
        else:
            st.error(
                "当前 MODMA→MPDD 迁移未显示稳定 AUC 增量。"
                "MODMA 保留为辅助研究数据，不进入老年主模型。"
            )
        st.caption(
            "目标域验证固定为 MPDD 官方 label2，所有条件共享同一受试者切分。"
        )
    else:
        st.info("尚未运行 MODMA→MPDD 迁移验证。")

    st.markdown("#### 使用边界")
    st.markdown(
        "- 允许：跨年龄段语音预训练、目标域迁移、鲁棒性和校准研究。\n"
        "- 禁止：作为老年外部验证、替代临床诊断、与 MPDD/CHARLS 按行拼接。\n"
        "- 原始音频、量表与派生特征不得上传公开仓库或第三方模型。"
    )


def render_mpdd() -> None:
    render_page_intro(
        "多模态数据",
        "MODAL · INDEPENDENT DATA DOMAINS",
        "MPDD、CMDC 与 MODMA 独立展示、独立评估，不混用年龄范围和采集协议不同的受试者。",
    )
    mpdd_tab, cmdc_tab, modma_tab = st.tabs(
        ["MPDD｜老年多模态", "CMDC｜中文外部验证", "MODMA｜跨年龄语音"]
    )
    with mpdd_tab:
        render_mpdd_dataset()
    with cmdc_tab:
        render_cmdc_external()
    with modma_tab:
        render_modma_auxiliary()


def render_diy() -> None:
    render_page_intro(
        "数据平衡处理结果",
        "REBALANCE · REPRODUCIBLE OUTPUTS",
        "集中查看 SMOTE-Tomek 平衡表、方法对比、完整指标和特征重要性，所有结果保留在本机。",
    )
    diy_dir = PROJECT_ROOT.parent / "DIY"
    if not diy_dir.exists():
        st.info("还没有 DIY 结果文件夹，请先运行数据处理。")
        return

    st.markdown("#### 文件位置")
    st.code(str(diy_dir))

    balanced_path = diy_dir / "charls_smote_tomek_train.csv"
    if balanced_path.exists():
        balanced = pd.read_csv(balanced_path)
        st.markdown("#### 平衡后训练数据")
        cols = st.columns(4)
        cols[0].metric("样本量", f"{len(balanced):,}")
        cols[1].metric("特征数", balanced.shape[1] - 1)
        cols[2].metric("正负比例", "1 : 1")
        cols[3].metric("处理方法", "SMOTE-Tomek")
    else:
        st.info("还没有 SMOTE-Tomek 平衡训练数据。")

    comparison_path = diy_dir / "imbalance_comparison.csv"
    if comparison_path.exists():
        st.markdown("#### 失衡处理方法对比")
        comparison = pd.read_csv(comparison_path)
        st.dataframe(chinese_imbalance_report(comparison), width="stretch", hide_index=True)

    paper_path = diy_dir / "imbalance_paper_report.csv"
    if paper_path.exists():
        st.markdown("#### 论文完整指标")
        paper = pd.read_csv(paper_path)
        st.dataframe(paper, width="stretch", hide_index=True)

    model_path = diy_dir / "tabular_model_report.csv"
    if model_path.exists():
        st.markdown("#### 模型结果")
        report = pd.read_csv(model_path)
        st.dataframe(chinese_tabular_report(report), width="stretch", hide_index=True)

    importance_path = diy_dir / "feature_importance.csv"
    if importance_path.exists():
        importance = pd.read_csv(importance_path)
        importance["model"] = importance["model"].map(MODEL_LABELS).fillna(importance["model"])
        top = importance.sort_values("importance", ascending=False).head(20)
        fig = px.bar(
            top,
            x="importance",
            y="feature",
            color="model",
            orientation="h",
            labels={"importance": "重要性", "feature": "特征", "model": "模型"},
            color_discrete_sequence=["#2563eb", "#f59e0b", "#16a34a"],
        )
        fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")


def render_records() -> None:
    render_page_intro(
        "用户记录",
        "CASES · LONGITUDINAL RECORDS",
        "查询用户、查看档案与评估趋势；新建、编辑和删除分开操作，评估结果与当前用户保持联动。",
    )
    all_users = backend.list_users()
    st.session_state.user_list = all_users
    all_by_id = {u["id"]: u for u in all_users}
    risk_cn = {"low": "低风险", "medium": "中风险", "high": "高风险"}
    risk_short = {"low": "低", "medium": "中", "high": "高"}

    if st.session_state.selected_user_id not in all_by_id:
        st.session_state.selected_user_id = st.session_state.active_user_id
    if st.session_state.selected_user_id not in all_by_id and all_users:
        st.session_state.selected_user_id = all_users[0]["id"]

    histories_by_user = {
        u["id"]: backend.list_assessments(u["id"], limit=5000) for u in all_users
    }
    risk_counts = {"low": 0, "medium": 0, "high": 0, "none": 0}
    total_assessments = 0
    for user in all_users:
        history = histories_by_user[user["id"]]
        total_assessments += len(history)
        latest = history[0] if history else None
        risk_counts[latest.get("risk_level") if latest else "none"] += 1

    st.markdown("#### 用户风险总览")
    overview_cols = st.columns(5)
    overview_cols[0].metric("用户总数", len(all_users))
    overview_cols[1].metric("高风险", risk_counts["high"])
    overview_cols[2].metric("中风险", risk_counts["medium"])
    overview_cols[3].metric("低风险", risk_counts["low"])
    overview_cols[4].metric("评估次数", total_assessments)
    if total_assessments:
        dist_df = pd.DataFrame(
            {
                "风险等级": ["高风险", "中风险", "低风险"],
                "人数": [risk_counts["high"], risk_counts["medium"], risk_counts["low"]],
            }
        )
        dist_fig = px.bar(
            dist_df,
            x="风险等级",
            y="人数",
            color="风险等级",
            color_discrete_map={"高风险": "#dc2626", "中风险": "#f59e0b", "低风险": "#16a34a"},
            text="人数",
        )
        dist_fig.update_layout(height=240, margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
        st.plotly_chart(dist_fig, width="stretch")

    left, right = st.columns([0.34, 0.66], gap="large")

    with left:
        st.markdown(
            '<div class="record-detail-kicker">Find record</div>',
            unsafe_allow_html=True,
        )
        search = st.text_input("按姓名 / 编号 / 备注查询", key="user_query")
        search = (search or "").strip()
        if search:
            q = search.lower()
            users = [
                u
                for u in all_users
                if q in str(u.get("name") or "").lower()
                or q in str(u.get("id") or "").lower()
                or q in str(u.get("note") or "").lower()
            ]
        else:
            users = all_users
        user_by_id = {u["id"]: u for u in users}
        st.caption(f"共 {len(users)} 位用户")
        st.markdown("#### 用户列表")
        if not users:
            st.info("没有匹配的用户，可调整查询条件或新建用户。")
        for user in users:
            uid = user["id"]
            history = histories_by_user.get(uid, [])
            latest = history[0] if history else None
            risk = latest.get("risk_level") if latest else None
            risk_text = risk_cn.get(risk, "暂无评估")
            risk_color = {"low": "#16a34a", "medium": "#f59e0b", "high": "#dc2626"}.get(
                risk, "#64748b"
            )
            is_active = uid == st.session_state.active_user_id
            gender = "女" if user.get("gender") == "female" else "男"
            name = user.get("name", "未命名")
            st.markdown(
                f'<div class="user-card{" active" if is_active else ""}">'
                f'<div class="user-avatar">{name[:1]}</div>'
                f'<div class="user-card-body">'
                f'<div class="user-card-name">{name}</div>'
                f'<div style="color:var(--muted);font-size:0.85rem;">'
                f"{user.get('age', '-')} 岁 · {gender} · 共病 {user.get('comorbidity_count', '-')} 项 · "
                f"评估 {len(history)} 次</div>"
                f'<div style="color:{risk_color};font-weight:650;">'
                f'<span class="risk-dot" style="background:{risk_color};"></span>'
                f"最近评估：{risk_text}</div>"
                f"</div></div>",
                unsafe_allow_html=True,
            )
            card_cols = st.columns(2)
            with card_cols[0]:
                if st.button("查看详情", key=f"view_user_{uid}", width="stretch"):
                    st.session_state.selected_user_id = uid
                    st.rerun()
            with card_cols[1]:
                if st.button("设为当前", key=f"set_user_{uid}", width="stretch"):
                    st.session_state.active_user_id = uid
                    st.session_state.selected_user_id = uid
                    st.rerun()

        with st.expander("新建用户", expanded=not all_users):
            with st.form("new_user_form"):
                new_name = st.text_input("新用户姓名 / 编号", key="new_user_name_record")
                new_age = st.number_input("新用户年龄", 60, 100, 70, key="new_user_age")
                new_gender = st.selectbox(
                    "新用户性别",
                    ["女", "男"],
                    key="new_user_gender",
                )
                new_marital = st.selectbox(
                    "新用户婚姻状况",
                    ["有伴侣", "独居 / 丧偶 / 离异"],
                    key="new_user_marital",
                )
                new_comorbidity = st.number_input(
                    "新用户慢性病数量", 0, 10, 1, key="new_user_comorbidity"
                )
                new_health = st.select_slider(
                    "新用户自评健康",
                    [1, 2, 3, 4, 5],
                    key="new_user_health",
                )
                new_followup = st.selectbox(
                    "随访 / 独立诊断标签",
                    ["未知", "无抑郁", "有抑郁"],
                    key="new_user_followup",
                )
                new_note = st.text_area("新用户备注（可选）", key="new_user_note")
                submitted_new = st.form_submit_button("创建用户", type="primary")
            if submitted_new:
                new_name = (new_name or "").strip()
                if not new_name:
                    st.warning("姓名 / 编号不能为空")
                else:
                    created = backend.create_user(
                        name=new_name,
                        age=int(new_age),
                        gender="female" if new_gender == "女" else "male",
                        marital_status="partner" if new_marital == "有伴侣" else "single",
                        comorbidity_count=int(new_comorbidity),
                        self_rated_health=int(new_health),
                        followup_label=(
                            None
                            if new_followup == "未知"
                            else 1
                            if new_followup == "有抑郁"
                            else 0
                        ),
                        note=(new_note or "").strip() or None,
                    )
                    st.session_state.selected_user_id = created["id"]
                    st.session_state.active_user_id = created["id"]
                    st.session_state.profile_loaded_user_id = created["id"]
                    st.session_state.profile_loaded_updated_at = created.get("updated_at")
                    st.session_state.user_list = backend.list_users()
                    st.rerun()

        edit_id = st.session_state.selected_user_id
        with st.expander("编辑所选用户", expanded=bool(edit_id and edit_id in all_by_id)):
            if not edit_id or edit_id not in all_by_id:
                st.caption("先在左侧选择一位用户再编辑。")
            else:
                default = all_by_id[edit_id]
                with st.form("edit_user_form"):
                    edit_name = st.text_input(
                        "姓名 / 编号", value=default.get("name", ""), key="edit_user_name"
                    )
                    edit_age = st.number_input(
                        "年龄", 60, 100, int(default.get("age") or 70), key="edit_user_age"
                    )
                    edit_gender = st.selectbox(
                        "性别",
                        ["女", "男"],
                        index=0 if default.get("gender") != "male" else 1,
                        key="edit_user_gender",
                    )
                    edit_marital = st.selectbox(
                        "婚姻状况",
                        ["有伴侣", "独居 / 丧偶 / 离异"],
                        index=0 if default.get("marital_status") != "single" else 1,
                        key="edit_user_marital",
                    )
                    edit_comorbidity = st.number_input(
                        "慢性病数量",
                        0,
                        10,
                        int(default.get("comorbidity_count") or 1),
                        key="edit_user_comorbidity",
                    )
                    edit_health = st.select_slider(
                        "自评健康",
                        [1, 2, 3, 4, 5],
                        value=int(default.get("self_rated_health") or 3),
                        key="edit_user_health",
                    )
                    edit_followup = st.selectbox(
                        "随访 / 独立诊断标签",
                        ["未知", "无抑郁", "有抑郁"],
                        index={
                            None: 0,
                            1: 2,
                            0: 1,
                        }.get(default.get("followup_label"), 0),
                        key="edit_user_followup",
                    )
                    edit_note = st.text_area(
                        "备注（可选）", value=default.get("note", ""), key="edit_user_note"
                    )
                    submitted_edit = st.form_submit_button("保存修改", type="primary")
                if submitted_edit:
                    edit_name = (edit_name or "").strip()
                    if not edit_name:
                        st.warning("姓名 / 编号不能为空")
                    else:
                        backend.update_user(
                            edit_id,
                            name=edit_name,
                            age=int(edit_age),
                            gender="female" if edit_gender == "女" else "male",
                            marital_status="partner" if edit_marital == "有伴侣" else "single",
                            comorbidity_count=int(edit_comorbidity),
                            self_rated_health=int(edit_health),
                            followup_label=(
                                None
                                if edit_followup == "未知"
                                else 1
                                if edit_followup == "有抑郁"
                                else 0
                            ),
                            note=(edit_note or "").strip() or None,
                        )
                        st.session_state.user_list = backend.list_users()
                        st.rerun()

        with st.expander("数据备份 / 恢复", expanded=False):
            backup = backend.export_users()
            backup_json = json.dumps(backup, ensure_ascii=False, indent=2)
            st.download_button(
                "导出全部用户数据",
                data=backup_json.encode("utf-8"),
                file_name="elderly_depression_users_backup.json",
                mime="application/json",
                width="stretch",
            )
            uploaded = st.file_uploader("导入备份 JSON", type=["json"], key="user_backup_upload")
            replace_mode = st.checkbox("清空现有数据后恢复（谨慎）", key="backup_replace_mode")
            if uploaded is not None:
                try:
                    payload = json.loads(uploaded.getvalue().decode("utf-8"))
                    if st.button("导入备份", type="primary", key="import_backup_btn"):
                        mode = "replace" if replace_mode else "merge"
                        result = backend.import_users(payload, mode=mode)
                        st.success(
                            f"已导入 {result.get('users', 0)} 位用户、"
                            f"{result.get('assessments', 0)} 条评估记录。"
                        )
                        st.session_state.user_list = backend.list_users()
                        st.rerun()
                except Exception as exc:
                    st.error(f"备份文件解析失败：{exc}")

    with right:
        st.markdown(
            '<div class="record-detail-kicker">Selected record</div>',
            unsafe_allow_html=True,
        )
        selected_id = st.session_state.selected_user_id
        if not selected_id or selected_id not in all_by_id:
            st.info("点击左侧用户卡片查看档案、评估历史和风险趋势。")
            return

        user = all_by_id[selected_id]
        all_history = histories_by_user.get(selected_id, [])
        gender = "女" if user.get("gender") == "female" else "男"
        marital = (
            "有伴侣" if user.get("marital_status") == "partner" else "独居 / 丧偶 / 离异"
        )
        health_labels = {1: "很好", 2: "好", 3: "一般", 4: "较差", 5: "很差"}

        name = user.get("name", "未命名")
        st.markdown(
            f'<div class="record-detail-head">'
            f'<div class="user-avatar">{name[:1]}</div>'
            f'<div><div class="record-detail-name">{name}</div>'
            f'<div class="record-meta">'
            f'<span class="tag-pill">{user.get("age", "-")} 岁</span>'
            f'<span class="tag-pill">{gender}</span>'
            f'<span class="tag-pill">共病 {user.get("comorbidity_count", "-")} 项</span>'
            f'<span class="tag-pill">评估 {len(all_history)} 次</span>'
            f"</div></div></div>",
            unsafe_allow_html=True,
        )
        if all_history:
            probs = [float(r.get("depression_probability") or 0) for r in all_history]
            high_count = sum(1 for r in all_history if r.get("risk_level") == "high")
            metric_cols = st.columns(4)
            metric_cols[0].metric(
                "最近风险",
                risk_short.get(all_history[0].get("risk_level"), "暂无"),
            )
            metric_cols[1].metric("最近概率", f"{probs[0]:.0%}")
            metric_cols[2].metric("平均概率", f"{sum(probs) / len(probs):.0%}")
            metric_cols[3].metric("高风险次数", high_count)
        else:
            metric_cols = st.columns(4)
            metric_cols[0].metric("评估次数", 0)
            metric_cols[1].metric("最近概率", "暂无")
            metric_cols[2].metric("平均概率", "暂无")
            metric_cols[3].metric("高风险次数", 0)
        st.caption(
            f"婚姻：{marital} · 自评健康：{health_labels.get(int(user.get('self_rated_health') or 3), '-')}"
            + (f" · 备注：{user.get('note')}" if user.get("note") else "")
        )
        followup_cn = {1: "有抑郁", 0: "无抑郁", None: "未知"}.get(
            user.get("followup_label"), "未知"
        )
        st.caption(f"随访 / 独立诊断标签：{followup_cn}")

        action_cols = st.columns(2)
        with action_cols[0]:
            if st.button("设为当前用户并去评估", type="primary", width="stretch"):
                st.session_state.active_user_id = selected_id
                st.session_state.assessment_stage = "setup"
                st.session_state.assessment_prefill = None
                navigate_to("风险评估")
        with action_cols[1]:
            if st.button("删除这位用户", width="stretch"):
                st.session_state.pending_delete_user = selected_id
        if st.session_state.get("pending_delete_user") == selected_id:
            st.warning("确认删除？该用户档案和全部评估记录都会被移除，无法恢复。")
            if st.button("确认删除", type="primary"):
                backend.delete_user(selected_id)
                if st.session_state.active_user_id == selected_id:
                    st.session_state.active_user_id = None
                    st.session_state.profile_loaded_user_id = None
                st.session_state.selected_user_id = None
                st.session_state.pending_delete_user = None
                st.rerun()

        single_export = {
            "exported_at": datetime.now().isoformat(),
            "user": user,
            "assessments": all_history,
        }
        st.download_button(
            "导出该用户档案与评估",
            data=json.dumps(single_export, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=f"user_{selected_id}_backup.json",
            mime="application/json",
            width="stretch",
            key=f"export_user_{selected_id}",
        )

        st.markdown("#### 查询评估记录")
        filter_cols = st.columns(2)
        risk_filter = filter_cols[0].selectbox(
            "风险等级",
            ["全部", "低", "中", "高"],
            key=f"risk_filter_{selected_id}",
        )
        scale_filter = filter_cols[1].selectbox(
            "量表",
            ["全部"] + list(SCALE_LABELS.keys()),
            format_func=lambda x: "全部量表" if x == "全部" else SCALE_LABELS[x],
            key=f"scale_filter_{selected_id}",
        )
        risk_code = {"低": "low", "中": "medium", "高": "high"}.get(risk_filter)
        history = [
            r
            for r in all_history
            if (risk_code is None or r.get("risk_level") == risk_code)
            and (scale_filter == "全部" or r.get("scale_name") == scale_filter)
        ]
        if not history:
            st.info("这位用户还没有符合筛选条件的评估记录。")
            return

        latest = history[0]
        latest_color = {"low": "#16a34a", "medium": "#f59e0b", "high": "#dc2626"}.get(
            latest.get("risk_level"), "#64748b"
        )
        st.markdown("#### 最近一次评估")
        latest_cols = st.columns([0.40, 0.60])
        with latest_cols[0]:
            st.plotly_chart(
                risk_gauge(float(latest.get("depression_probability") or 0)),
                width="stretch",
            )
        with latest_cols[1]:
            st.markdown(
                f'<span class="risk-badge" style="color:{latest_color};">'
                f"{risk_cn.get(latest.get('risk_level'), '暂无')}</span>",
                unsafe_allow_html=True,
            )
            st.caption(
                f"量表：{SCALE_LABELS.get(latest.get('scale_name'), latest.get('scale_name'))} · "
                f"量表分 {latest.get('scale_score')}"
            )
            cues = latest.get("language_cues") or []
            if cues:
                cue_text = "、".join(
                    c["cue"] if isinstance(c, dict) else str(c) for c in cues
                )
                st.markdown(f"**语言线索：** {cue_text}")

        trend = pd.DataFrame(
            [
                {
                    "记录时间": r.get("created_at", ""),
                    "抑郁概率": float(r.get("depression_probability") or 0),
                    "风险等级": r.get("risk_level"),
                    "量表分": r.get("scale_score"),
                    "量表": r.get("scale_name"),
                    "id": r.get("id"),
                }
                for r in history
            ]
        )
        trend["时间"] = pd.to_datetime(trend["记录时间"], errors="coerce")
        trend = trend.sort_values("时间").reset_index(drop=True)

        st.markdown("#### 抑郁风险趋势")
        point_colors = [{"low": "#16a34a", "medium": "#f59e0b", "high": "#dc2626"}.get(
            r, "#64748b"
        ) for r in trend["风险等级"]]
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=trend["时间"],
                y=trend["抑郁概率"],
                mode="lines+markers",
                line=dict(color="#2563eb", width=2.5),
                marker=dict(size=11, color=point_colors, line=dict(color="#ffffff", width=1)),
                hovertemplate="%{y:.0%}<extra></extra>",
            )
        )
        fig_trend.add_hline(y=0.4, line_dash="dash", line_color="#f59e0b", annotation_text="中风险线")
        fig_trend.add_hline(y=0.7, line_dash="dash", line_color="#dc2626", annotation_text="高风险线")
        fig_trend.update_layout(
            height=300,
            yaxis_tickformat=".0%",
            margin=dict(l=10, r=10, t=30, b=10),
            showlegend=False,
        )
        st.plotly_chart(fig_trend, width="stretch")

        hist = trend.rename(
            columns={
                "时间": "记录时间",
                "量表分": "量表分",
            }
        )
        hist["记录时间"] = hist["记录时间"].dt.strftime("%m-%d %H:%M")
        hist["风险等级"] = hist["风险等级"].map(risk_short).fillna(hist["风险等级"])
        display_cols = ["记录时间", "抑郁概率", "风险等级", "量表分", "量表"]
        st.markdown("#### 评估记录")
        st.dataframe(hist[display_cols], width="stretch", hide_index=True)

        csv_bytes = hist[display_cols].to_csv(index=False, encoding="utf-8-sig").encode("utf-8")
        st.download_button(
            "导出评估历史 CSV",
            data=csv_bytes,
            file_name=f"user_{selected_id}_history.csv",
            mime="text/csv",
        )

        record_id = st.selectbox(
            "查看单次评估详情",
            trend["id"].tolist(),
            format_func=lambda rid: next(
                (r["记录时间"] for r in hist.to_dict("records") if r["id"] == rid),
                rid,
            ),
        )
        detail = next((r for r in history if r["id"] == record_id), None)
        if detail:
            detail_cols = st.columns(4)
            detail_cols[0].metric(
                "抑郁概率", f"{float(detail.get('depression_probability') or 0):.0%}"
            )
            detail_cols[1].metric(
                "风险等级", risk_short.get(detail.get("risk_level"), detail.get("risk_level"))
            )
            detail_cols[2].metric("量表分", detail.get("scale_score"))
            detail_cols[3].metric(
                "融合方式", "已学习" if detail.get("fusion_mode") == "learned" else "文献先验"
            )
            st.json({k: v for k, v in detail.items() if k not in {"user_id", "id"}})


def data_health_markdown(report: dict) -> str:
    lines = [
        "# 数据健康体检报告",
        "",
        f"生成时间：{report.get('generated_at', '')}",
        "",
        f"总体状态：{'健康' if report.get('healthy') else '有异常'}",
        f"阻断问题：{report.get('issue_count', 0)}",
        f"风险提示：{report.get('warning_count', 0)}",
        "",
    ]
    for item in report.get("issues", []) + report.get("warnings", []):
        lines.append(f"- [{item.get('source', '')}] {item.get('message', '')}")
    sources = report.get("sources", {})
    charls = sources.get("charls", {})
    mpdd = sources.get("mpdd", {})
    cmdc = sources.get("cmdc", {})
    syn = sources.get("synthetic", {})
    users = sources.get("users", {})
    lines += [
        "",
        "## CHARLS",
        "",
        f"- 就绪：{charls.get('ready', False)}",
        f"- 样本量：{charls.get('rows', 0)}",
        f"- 缺失率：{float(charls.get('missing_rate', 0)):.1%}",
        f"- 阳性率：{float(charls.get('positive_rate') or 0):.1%}",
        "",
        "## MPDD",
        "",
        f"- 就绪：{mpdd.get('ready', False)}",
        f"- 样本量：{mpdd.get('rows', 0)}",
        f"- 缺失率：{float(mpdd.get('missing_rate', 0)):.1%}",
        f"- 标签：{mpdd.get('has_label', False)}",
        f"- 官方标签受试者：{(mpdd.get('label_audit') or {}).get('labeled_subjects', 0)}",
        f"- 未标注受试者：{(mpdd.get('label_audit') or {}).get('unlabeled_subjects', 0)}",
        f"- 官方阳性 / 阴性：{(mpdd.get('label_audit') or {}).get('label2_positive', 0)} / {(mpdd.get('label_audit') or {}).get('label2_negative', 0)}",
        f"- 与 PHQ-9 阈值口径不一致：{(mpdd.get('label_audit') or {}).get('threshold_disagreement', 0)}",
        "",
        "## CMDC 中文外部验证",
        "",
        f"- 就绪：{cmdc.get('ready', False)}",
        f"- 受试者：{cmdc.get('rows', 0)}",
        f"- HC / MDD：{cmdc.get('hc_subjects', 0)} / {cmdc.get('mdd_subjects', 0)}",
        f"- 全模态完整病例：{cmdc.get('complete_multimodal_subjects', 0)}",
        f"- 适用人群：{cmdc.get('age_scope_warning', '混合成人，非老年专属')}",
        f"- 许可：{cmdc.get('license_boundary', '')}",
        "",
        "## 模拟数据",
        "",
        f"- 就绪：{syn.get('ready', False)}",
        f"- 对话模拟组验证：{syn.get('dialogue_feasible', False)}",
        f"- 表格模拟组样本：{syn.get('tabular_rows', 0)}",
        f"- 片段级增强：{syn.get('augmentation_ready', False)}",
        "",
        "## 用户记录",
        "",
        f"- 用户数：{users.get('users', 0)}",
        f"- 评估数：{users.get('assessments', 0)}",
        f"- 缺失关键字段：{sum((users.get('missing_fields') or {}).values())}",
        "",
        "---",
        "",
        "本报告仅用于科研数据质量检查，不替代临床诊断。",
    ]
    return "\n".join(lines)


def render_data_health() -> None:
    render_page_intro(
        "数据健康体检",
        "QUALITY · DATA READINESS",
        "自动检查 CHARLS、MPDD、CMDC、模拟组与用户记录的数据质量；接入新数据前建议先运行体检。",
    )
    report = backend.data_health()
    cols = st.columns(4)
    cols[0].metric("总体状态", "健康" if report.get("healthy") else "有异常")
    cols[1].metric("阻断问题", report.get("issue_count", 0))
    cols[2].metric("风险提示", report.get("warning_count", 0))
    cols[3].metric(
        "生成时间",
        str(report.get("generated_at", ""))[11:19] or "-",
    )

    issues = report.get("issues", [])
    warnings = report.get("warnings", [])
    if not issues and not warnings:
        st.success("所有数据源均通过健康检查。")
    else:
        if issues:
            st.error(f"发现 {len(issues)} 个阻断问题，需要先处理后再用于训练或评估。")
        if warnings:
            st.warning(
                f"发现 {len(warnings)} 个风险提示，不阻断运行，但需要在汇报和模型卡中说明。"
            )
        checks = pd.DataFrame(
            [
                {
                    "级别": "阻断",
                    "数据源": item.get("source", "未标注"),
                    "说明": item.get("message", ""),
                }
                for item in issues
            ]
            + [
                {
                    "级别": "提示",
                    "数据源": item.get("source", "未标注"),
                    "说明": item.get("message", ""),
                }
                for item in warnings
            ]
        )
        with st.expander("查看检查明细", expanded=bool(issues)):
            st.dataframe(checks, width="stretch", hide_index=True)

    sources = report.get("sources", {})
    charls = sources.get("charls", {})
    if charls.get("ready"):
        with st.expander("CHARLS 养老调查数据", expanded=True):
            charls_cols = st.columns(4)
            charls_cols[0].metric("样本量", charls.get("rows", 0))
            charls_cols[1].metric("缺失率", f"{float(charls.get('missing_rate', 0)):.1%}")
            charls_cols[2].metric("阳性率", f"{float(charls.get('positive_rate') or 0):.1%}")
            imbalance = charls.get("imbalance_ratio")
            charls_cols[3].metric(
                "失衡比例",
                f"1:{imbalance:.1f}" if imbalance is not None else "-",
            )
    else:
        st.info("CHARLS 标准表尚未生成，可在“养老调查数据”页构建。")
        if st.button("前往养老调查数据", key="goto_charls_page"):
            navigate_to("养老调查数据")

    mpdd = sources.get("mpdd", {})
    if mpdd.get("ready"):
        with st.expander("MPDD 多模态数据", expanded=True):
            mpdd_cols = st.columns(4)
            mpdd_cols[0].metric("样本量", mpdd.get("rows", 0))
            mpdd_cols[1].metric("缺失率", f"{float(mpdd.get('missing_rate', 0)):.1%}")
            mpdd_cols[2].metric(
                "官方 label2 阳性率",
                f"{float(mpdd.get('positive_rate') or 0):.1%}"
                if mpdd.get("positive_rate") is not None
                else "无标签",
            )
            fold_counts = mpdd.get("fold_counts") or {}
            mpdd_cols[3].metric(
                "训练/测试",
                f"{fold_counts.get('train', 0)}/{fold_counts.get('test', 0)}",
            )
            audit = mpdd.get("label_audit") or {}
            st.caption(
                f"官方标签 {audit.get('labeled_subjects', 0)} 人，"
                f"未标注 {audit.get('unlabeled_subjects', 0)} 人；"
                f"PHQ-9 ≥{audit.get('phq9_threshold', 8)} 与官方 label2 "
                f"不一致 {audit.get('threshold_disagreement', 0)} 人。"
            )
            modalities = mpdd.get("modalities") or {}
            if modalities:
                mod_df = pd.DataFrame(
                    [
                        {
                            "模态": MODALITY_LABELS.get(key, key),
                            "特征数": info.get("columns", 0),
                            "覆盖率": f"{float(info.get('coverage', 0)):.1%}",
                        }
                        for key, info in modalities.items()
                    ]
                )
                st.dataframe(mod_df, width="stretch", hide_index=True)
    else:
        st.info("MPDD 特征表尚未构建，可在“多模态数据”页生成。")
        if st.button("前往多模态数据", key="goto_mpdd_page"):
            navigate_to("多模态数据")

    cmdc = sources.get("cmdc", {})
    if cmdc.get("ready"):
        with st.expander("CMDC 中文多模态外部验证", expanded=False):
            cmdc_cols = st.columns(4)
            cmdc_cols[0].metric("受试者", cmdc.get("rows", 0))
            cmdc_cols[1].metric("HC / MDD", f"{cmdc.get('hc_subjects', 0)} / {cmdc.get('mdd_subjects', 0)}")
            cmdc_cols[2].metric("全模态", cmdc.get("complete_multimodal_subjects", 0))
            cmdc_cols[3].metric("访谈音频", f"{float(cmdc.get('audio_hours', 0)):.1f} 小时")
            st.caption(str(cmdc.get("age_scope_warning") or "混合成人样本，非老年专属"))
            modalities = cmdc.get("modalities") or {}
            if modalities:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "模态": info.get("label", key),
                                "覆盖人数": int(info.get("subjects", 0)),
                                "特征数": int(info.get("columns", 0)),
                                "覆盖率": f"{float(info.get('coverage', 0)):.1%}",
                            }
                            for key, info in modalities.items()
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
    else:
        st.info("CMDC 外部验证表尚未构建，可在“多模态数据”页生成。")
        if st.button("前往多模态数据构建 CMDC", key="goto_cmdc_page"):
            navigate_to("多模态数据")

    modma = sources.get("modma", {})
    if modma.get("ready"):
        with st.expander("MODMA 跨年龄辅助语音", expanded=False):
            modma_audit = modma.get("audit") or {}
            modma_audio = modma_audit.get("audio") or {}
            modma_meta = modma_audit.get("metadata") or {}
            modma_baseline = modma.get("baseline") or {}
            transfer_meta = modma.get("transfer_meta") or {}
            modma_cols = st.columns(4)
            modma_cols[0].metric(
                "受试者",
                modma_audio.get("subject_directories", 0),
            )
            modma_cols[1].metric(
                "可读语音",
                (
                    int(modma_audio.get("actual_wav_files", 0))
                    - int(modma_audio.get("unreadable_wav_files", 0))
                ),
            )
            modma_cols[2].metric(
                "源内 AUC",
                f"{float(modma_baseline.get('auc_mean', 0)):.3f}"
                if modma_baseline
                else "未训练",
            )
            modma_cols[3].metric(
                "迁移结论",
                "可复核"
                if transfer_meta.get("recommended_for_main_model")
                else "不进入主模型",
            )
            st.caption(
                f"年龄 {int(modma_meta.get('age_min', 0))}–"
                f"{int(modma_meta.get('age_max', 0))} 岁；"
                "临床 MDD/HC，不是老年专属队列。"
            )
    else:
        st.info("MODMA 辅助语音尚未接入。")

    syn = sources.get("synthetic", {})
    if syn.get("ready"):
        with st.expander("模拟数据", expanded=False):
            syn_cols = st.columns(4)
            syn_cols[0].metric("对话样本", syn.get("dialogue_rows", 0))
            syn_cols[1].metric("表格样本", syn.get("tabular_rows", 0))
            syn_cols[2].metric("v3 验证", "通过" if syn.get("v3_feasible") else "未通过")
            syn_cols[3].metric("片段增强", "已生成" if syn.get("augmentation_ready") else "未生成")
    else:
        st.info("尚未生成模拟数据，不影响真实数据训练。")

    users = sources.get("users", {})
    with st.expander("用户记录", expanded=False):
        user_cols = st.columns(4)
        user_cols[0].metric("用户数", users.get("users", 0))
        user_cols[1].metric("评估数", users.get("assessments", 0))
        user_cols[2].metric(
            "缺失关键字段",
            sum((users.get("missing_fields") or {}).values()),
        )
        user_cols[3].metric("用户库大小", human_bytes(int(users.get("db_size_bytes", 0))))
        risk_dist = users.get("risk_distribution") or {}
        if sum(risk_dist.values()):
            st.dataframe(
                pd.DataFrame(
                    {
                        "风险等级": ["高风险", "中风险", "低风险", "暂无评估"],
                        "人数": [
                            risk_dist.get("high", 0),
                            risk_dist.get("medium", 0),
                            risk_dist.get("low", 0),
                            risk_dist.get("none", 0),
                        ],
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    cards = backend.model_cards()
    if cards:
        with st.expander("模型卡与用途边界", expanded=False):
            for card in cards:
                st.markdown(f"**{card.get('name', card.get('id', '模型'))}**")
                st.caption(
                    f"{card.get('dataset', '-')} · {card.get('population', '-')} · "
                    f"{card.get('role', '-')}"
                )
                metrics = card.get("metrics") or {}
                if metrics:
                    metric_cols = st.columns(min(4, len(metrics)))
                    for index, (name, value) in enumerate(metrics.items()):
                        label = {
                            "auc": "AUC",
                            "pr_auc": "PR-AUC",
                            "f1": "F1",
                            "accuracy": "准确率",
                            "sensitivity": "灵敏度",
                            "specificity": "特异度",
                            "brier": "Brier",
                        }.get(name, name)
                        shown = f"{float(value):.3f}" if isinstance(value, (int, float)) else str(value)
                        metric_cols[index % len(metric_cols)].metric(label, shown)
                st.caption(f"适用：{card.get('intended_use', '-')}")
                st.caption(f"禁止用途：{card.get('not_intended_for', '-')}")
                artifact = card.get("artifact") or {}
                digest = str(artifact.get("sha256") or "")
                if digest:
                    st.caption(
                        f"报告哈希：{digest[:12]}… · "
                        f"{human_bytes(int(artifact.get('size_bytes', 0)))}"
                    )
                fingerprint = str(card.get("dataset_fingerprint") or "")
                if fingerprint:
                    st.caption(
                        f"数据指纹：{fingerprint[:12]}… · "
                        f"特征模式 v{card.get('schema_version', '-')}"
                    )
                st.divider()

    st.download_button(
        "导出体检报告",
        data=data_health_markdown(report).encode("utf-8"),
        file_name=f"data_health_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
        mime="text/markdown",
        width="stretch",
    )


def render_comorbidity_trajectory_evidence() -> None:
    report = backend.comorbidity_trajectory_report()
    if not report.get("ready"):
        st.info("尚未生成 Wave 1–5 共病轨迹消融报告。")
        return

    summary = pd.DataFrame(report.get("summary") or [])
    comparisons = pd.DataFrame(report.get("comparisons") or [])
    temporal_summary = pd.DataFrame(report.get("temporal_summary") or [])
    temporal_comparisons = pd.DataFrame(
        report.get("temporal_comparisons") or []
    )
    audit = report.get("audit") or {}
    temporal_audit = report.get("temporal_audit") or {}
    archive_audit = report.get("archive_audit") or {}
    if summary.empty:
        st.info("共病轨迹报告为空。")
        return

    indexed = summary.set_index("baseline_id")
    trajectory_delta = comparisons[
        (comparisons["reference"] == "B3")
        & (comparisons["candidate"] == "B3T")
    ]
    forest_delta = comparisons[
        (comparisons["reference"] == "B4")
        & (comparisons["candidate"] == "B4T")
    ]
    metric_cols = st.columns(4)
    if "B3" in indexed.index:
        metric_cols[0].metric("B3 AUC", f"{float(indexed.loc['B3', 'auc']):.3f}")
    if "B3T" in indexed.index:
        metric_cols[1].metric("B3T AUC", f"{float(indexed.loc['B3T', 'auc']):.3f}")
    if not trajectory_delta.empty:
        row = trajectory_delta.iloc[0]
        metric_cols[2].metric(
            "轨迹 ΔAUC",
            f"{float(row['auc_delta']):+.4f}",
            help=(
                f"95% CI {float(row['auc_delta_ci_low']):+.4f}"
                f" 至 {float(row['auc_delta_ci_high']):+.4f}"
            ),
        )
        metric_cols[2].caption(
            f"95% CI {float(row['auc_delta_ci_low']):+.4f} 至 "
            f"{float(row['auc_delta_ci_high']):+.4f}"
        )
    if not forest_delta.empty:
        metric_cols[3].metric(
            "随机森林 ΔAUC",
            f"{float(forest_delta.iloc[0]['auc_delta']):+.4f}",
        )
    st.caption(
        f"数据：{int(audit.get('rows', 0)):,} 行 / "
        f"{int(audit.get('subjects', 0)):,} 名受试者 / "
        f"Wave {audit.get('waves', [])}。当前共病轨迹专项使用 wave1–5。"
    )
    archive_groups = archive_audit.get("groups") or {}
    authorized = archive_groups.get("wave1_5_existing_authorized") or {}
    quarantined = (
        archive_groups.get("wave6_authorized")
        or archive_groups.get("wave6_pending_authorization")
        or {}
    )
    wave6_status = archive_audit.get("wave6_status", "pending_authorization")
    if archive_audit:
        st.caption(
            "压缩包审计："
            f"{'通过' if archive_audit.get('zip_integrity') == 'ok' else '异常'}"
            f" · Wave 1–5 文件 {int(authorized.get('count', 0))} 个"
            f" · Wave 6 文件 {int(quarantined.get('count', 0))} 个"
            f" · 状态 {'已授权' if wave6_status == 'authorized' else '待授权'}"
        )

    display = summary[
        ["baseline_id", "model", "feature_set", "n_features", "auc", "pr_auc", "brier", "f1"]
    ].copy()
    display.columns = ["编号", "模型", "变量集", "变量数", "AUC", "PR-AUC", "Brier", "F1"]
    for column in ["AUC", "PR-AUC", "Brier", "F1"]:
        display[column] = display[column].map(lambda value: f"{float(value):.3f}")
    st.dataframe(display, width="stretch", hide_index=True)

    notes = [] if not trajectory_delta.empty else ["B3→B3T 比较缺失"]
    if not trajectory_delta.empty and float(
        trajectory_delta.iloc[0]["auc_delta_ci_low"]
    ) <= 0:
        notes.append("逻辑回归增量置信区间跨 0")
    if not forest_delta.empty and float(forest_delta.iloc[0]["auc_delta"]) <= 0:
        notes.append("轨迹增量未在随机森林中复现")
    if notes:
        st.warning("；".join(notes))
    else:
        st.success(
            "随机受试者分组验证中，共病轨迹在逻辑回归里呈小幅增量；"
            "是否跨波次稳定仍需结合下方前向验证判断。"
        )

    if not temporal_summary.empty:
        st.markdown("##### Wave 前向验证")
        temporal_display = temporal_summary[
            [
                "test_wave",
                "baseline_id",
                "n_features",
                "auc",
                "pr_auc",
                "brier",
                "f1",
            ]
        ].copy()
        temporal_display.columns = [
            "测试波次",
            "编号",
            "变量数",
            "AUC",
            "PR-AUC",
            "Brier",
            "F1",
        ]
        for column in ["AUC", "PR-AUC", "Brier", "F1"]:
            temporal_display[column] = temporal_display[column].map(
                lambda value: f"{float(value):.3f}"
            )
        st.dataframe(
            temporal_display,
            width="stretch",
            hide_index=True,
        )
        logistic_temporal = temporal_comparisons[
            (temporal_comparisons["reference"] == "B3")
            & (temporal_comparisons["candidate"] == "B3T")
        ]
        positive_waves = (
            logistic_temporal[
                logistic_temporal["auc_delta_ci_low"] > 0
            ]["test_wave"].tolist()
            if not logistic_temporal.empty
            else []
        )
        negative_waves = (
            logistic_temporal[
                logistic_temporal["auc_delta_ci_high"] < 0
            ]["test_wave"].tolist()
            if not logistic_temporal.empty
            else []
        )
        st.warning(
            "轨迹增量未跨波次稳定复现："
            f"置信区间全为正的波次 {positive_waves or '无'}；"
            f"置信区间全为负的波次 {negative_waves or '无'}。"
            "因此继续保留为研究特征，不进入主风险评分。"
        )
        overlap_rows = temporal_audit.get(
            "subject_overlap_by_test_wave",
            [],
        )
        overlap_text = "、".join(
            f"Wave {int(row.get('test_wave', 0))} "
            f"{int(row.get('overlapping_subjects', 0))}/"
            f"{int(row.get('test_subjects', 0))}"
            for row in overlap_rows
        )
        st.caption(
            "前向验证用较早波次训练、较晚波次测试；"
            "测试波次与早期训练波次的同一受试者重叠为 "
            f"{overlap_text or '未记录'}。"
            "该结果是队列内前向验证，不是独立外部队列验证。"
        )


def render_incremental_validation() -> None:
    render_page_intro(
        "增量验证",
        "EVIDENCE · ABLATION & BOUNDARIES",
        "比较理论基线、静态共病、疾病轨迹、传统模型和同人级模态组合；跨队列数据只做证据审计。",
    )
    st.markdown("#### CHARLS Wave 1–5 共病轨迹")
    render_comorbidity_trajectory_evidence()
    st.divider()
    if st.button(
        "运行理论基线与模态消融",
        type="primary",
        width="stretch",
        key="run_incremental_validation",
    ):
        with st.spinner("正在运行 CHARLS 分组基线和 MPDD 模态消融..."):
            result = backend.run_incremental_validation()
        if result:
            st.success("增量验证结果已更新")
        else:
            st.error("增量验证运行失败，请检查后端任务和数据表")
        st.rerun()

    reports = backend.incremental_validation_reports()
    if not reports.get("ready"):
        st.info("尚未生成增量验证结果。运行后会展示理论基线、模态贡献和跨源边界。")
        return

    charls = pd.DataFrame(reports.get("charls") or [])
    mpdd = pd.DataFrame(reports.get("mpdd") or [])
    charls_comparisons = pd.DataFrame(reports.get("charls_comparisons") or [])
    mpdd_comparisons = pd.DataFrame(reports.get("mpdd_comparisons") or [])
    audit = reports.get("cross_source_audit") or {}
    meta = reports.get("meta") or {}

    baseline_labels = {
        "B0": "B0 · 患病率",
        "B1": "B1 · 人口学",
        "B2": "B2 · 理论核心",
        "B3": "B3 · 静态共病完整",
        "B3T": "B3T · 共病轨迹",
        "B4": "B4 · 随机森林",
        "B4T": "B4T · 森林 + 轨迹",
    }
    feature_set_labels = {
        "population_prevalence": "训练折患病率",
        "demographic": "人口学",
        "theory_core": "理论核心",
        "theory_full": "理论完整 + 静态慢病",
        "theory_full_with_comorbidity_trajectory": "理论完整 + 静态慢病 + 共病轨迹",
    }

    metrics = st.columns(4)
    if not charls.empty and "auc" in charls.columns:
        best_charls = charls.sort_values("auc", ascending=False).iloc[0]
        metrics[0].metric(
            "CHARLS 最优基线",
            f"{best_charls.get('baseline_id', '-')} · AUC {float(best_charls['auc']):.3f}",
        )
    trajectory_comparison = charls_comparisons[
        (charls_comparisons["reference"] == "B3")
        & (charls_comparisons["candidate"] == "B3T")
    ]
    trajectory_delta = (
        float(trajectory_comparison.iloc[0]["auc_delta"])
        if not trajectory_comparison.empty
        else None
    )
    metrics[1].metric(
        "共病轨迹增量",
        f"{trajectory_delta:+.3f}" if trajectory_delta is not None else "待验证",
        help="B3T 相对 B3：加入波次可观察的疾病顺序、病程时间和级联特征。",
    )
    if not mpdd.empty and "auc_mean" in mpdd.columns:
        candidates = mpdd[mpdd["modalities"] != "prevalence"]
        best_mpdd = candidates.sort_values("auc_mean", ascending=False).iloc[0]
        metrics[2].metric(
            "MPDD 最优模态组合",
            f"AUC {float(best_mpdd['auc_mean']):.3f}",
        )
        metrics[2].caption(
            str(best_mpdd.get("modalities", "-")).replace("+", " + ")
        )
    pairing = audit.get("pairing") or {}
    metrics[3].metric(
        "CHARLS–MPDD 同人配对",
        "否" if pairing.get("CHARLS__MPDD") is False else "未确认",
    )

    st.markdown("#### CHARLS 理论基线")
    if not charls.empty:
        display = charls[
            [
                "baseline_id",
                "model",
                "feature_set",
                "n_features",
                "auc",
                "pr_auc",
                "brier",
                "ece",
                "f1",
            ]
        ].rename(
            columns={
                "baseline_id": "编号",
                "model": "模型",
                "feature_set": "变量集",
                "n_features": "变量数",
                "auc": "AUC",
                "pr_auc": "PR-AUC",
                "brier": "Brier",
                "ece": "ECE",
                "f1": "F1",
            }
        )
        display["编号"] = (
            display["编号"].map(baseline_labels).fillna(display["编号"])
        )
        display["变量集"] = display["变量集"].map(feature_set_labels).fillna(
            display["变量集"]
        )
        for column in ["AUC", "PR-AUC", "Brier", "ECE", "F1"]:
            display[column] = display[column].map(
                lambda value: f"{float(value):.3f}"
            )
        st.dataframe(display, width="stretch", hide_index=True)
        fig_charls = px.bar(
            charls,
            x="baseline_id",
            y=["auc", "pr_auc", "brier"],
            barmode="group",
            color_discrete_map={
                "auc": "#2563eb",
                "pr_auc": "#0f766e",
                "brier": "#b45309",
            },
            labels={
                "baseline_id": "基线",
                "value": "指标值",
                "variable": "指标",
            },
        )
        fig_charls.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_charls, width="stretch")
        if not charls_comparisons.empty:
            comparison_display = charls_comparisons[
                [
                    "reference",
                    "candidate",
                    "auc_delta",
                    "auc_delta_ci_low",
                    "auc_delta_ci_high",
                    "brier_delta",
                ]
            ].rename(
                columns={
                    "reference": "参考基线",
                    "candidate": "新增对照",
                    "auc_delta": "ΔAUC",
                    "auc_delta_ci_low": "ΔAUC CI 下限",
                    "auc_delta_ci_high": "ΔAUC CI 上限",
                    "brier_delta": "ΔBrier",
                }
            )
            comparison_display["参考基线"] = comparison_display["参考基线"].map(
                baseline_labels
            ).fillna(comparison_display["参考基线"])
            comparison_display["新增对照"] = comparison_display["新增对照"].map(
                baseline_labels
            ).fillna(comparison_display["新增对照"])
            for column in comparison_display.columns[2:]:
                comparison_display[column] = comparison_display[column].map(
                    lambda value: f"{float(value):+.3f}"
                )
            st.dataframe(comparison_display, width="stretch", hide_index=True)
        with st.expander("共病轨迹特征口径", expanded=False):
            st.markdown(
                "**B3T / B4T** 在不改变标签和受试者切分的前提下，加入："
                "首次观察到慢病的波次、同波次多病标记、首个至第二个病种的间隔、"
                "观测期内新诊断数量、疾病进展速度、中心疾病负担、末端疾病负担，"
                "以及关节炎→高血压→血脂异常/心脏病/糖尿病等证据约束序列。\n\n"
                "当前标准化表只有 Wave 1–5 的疾病状态，没有原始问卷中的首次确诊年龄，"
                "因此这里属于“波次观察轨迹”；已确保每一行只使用当前及既往波次，"
                "不会读取未来诊断。方法依据：Chen et al., BMC Public Health, "
                "2024, doi:10.1186/s12889-024-17890-7。\n\n"
                "另行输出基线患病、左删失、随访新发数量和首次新发延迟等 8 项"
                "敏感性字段，用于区分研究前已患病与研究期新观察到的疾病。"
                "这些字段当前只用于数据审计，未进入 B3T / B4T 主增量模型。"
            )

    st.markdown("#### MPDD 同人级模态消融")
    if not mpdd.empty:
        display_mpdd = mpdd[
            [
                "modalities",
                "n_modalities",
                "auc_mean",
                "pr_auc_mean",
                "brier_mean",
                "ece_mean",
                "f1_mean",
            ]
        ].copy()
        display_mpdd = display_mpdd.sort_values(
            ["auc_mean", "pr_auc_mean"],
            ascending=False,
        )
        display_mpdd["modalities"] = display_mpdd["modalities"].str.replace(
            "+", " + ", regex=False
        )
        display_mpdd = display_mpdd.rename(
            columns={
                "modalities": "模态组合",
                "n_modalities": "模态数",
                "auc_mean": "AUC 均值",
                "pr_auc_mean": "PR-AUC 均值",
                "brier_mean": "Brier 均值",
                "ece_mean": "ECE 均值",
                "f1_mean": "F1 均值",
            }
        )
        for column in ["AUC 均值", "PR-AUC 均值", "Brier 均值", "ECE 均值", "F1 均值"]:
            display_mpdd[column] = display_mpdd[column].map(
                lambda value: f"{float(value):.3f}"
            )
        st.dataframe(display_mpdd, width="stretch", hide_index=True)
        chart_mpdd = mpdd[mpdd["modalities"] != "prevalence"].copy()
        fig_mpdd = px.bar(
            chart_mpdd.sort_values("auc_mean", ascending=False).head(10),
            x="modalities",
            y="auc_mean",
            color="n_modalities",
            labels={
                "modalities": "模态组合",
                "auc_mean": "AUC 均值",
                "n_modalities": "模态数",
            },
        )
        fig_mpdd.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_mpdd, width="stretch")
        if not mpdd_comparisons.empty:
            comparison_display = mpdd_comparisons[
                [
                    "candidate",
                    "auc_delta_candidate_minus_full",
                    "auc_wilcoxon_p_holm",
                    "brier_delta_candidate_minus_full",
                    "brier_wilcoxon_p_holm",
                ]
            ].rename(
                columns={
                    "candidate": "与完整四模态相比",
                    "auc_delta_candidate_minus_full": "ΔAUC",
                    "auc_wilcoxon_p_holm": "ΔAUC Holm P",
                    "brier_delta_candidate_minus_full": "ΔBrier",
                    "brier_wilcoxon_p_holm": "ΔBrier Holm P",
                }
            )
            for column in comparison_display.columns[1:]:
                comparison_display[column] = comparison_display[column].map(
                    lambda value: f"{float(value):.3f}"
                )
            st.dataframe(comparison_display, width="stretch", hide_index=True)

    st.markdown("#### 证据边界")
    fine_tune = meta.get("fine_tuning_boundary") or {}
    if fine_tune:
        st.warning(
            "当前未进行临床端到端大模型全参数微调："
            f"{fine_tune.get('reason', '样本与独立标签不足')}"
        )
        st.caption(f"当前可做的适配对照：{fine_tune.get('available_adaptation', '-')}")
    if audit:
        st.markdown(
            "- **允许**：源内受试者级验证、同源模态消融、跨源概率校准与领域适配\n"
            "- **禁止**：不同受试者特征拼接、随机配对证明同人融合、混用不同量表标签"
        )
        with st.expander("查看跨源审计明细", expanded=False):
            st.json(audit)


def render_smoothing_calibration() -> None:
    render_page_intro(
        "统计校正",
        "CALIBRATION · SMALL-SAMPLE CONTROL",
        "针对小样本、缺失与时序噪声做统计校正：小亚组使用概率收缩，片段特征比较稳健聚合。",
    )
    flash = st.session_state.pop("smoothing_flash", None)
    if flash:
        st.success(flash)

    action_cols = st.columns(2)
    with action_cols[0]:
        if st.button("运行小样本概率收缩", width="stretch", key="run_subgroup_shrinkage"):
            with st.spinner("正在计算小样本概率收缩..."):
                result = backend.run_subgroup_shrinkage()
            if result:
                st.session_state.smoothing_flash = "小样本概率收缩结果已更新"
            else:
                st.error("概率收缩运行失败，请检查后端和亚组报告")
            st.rerun()
    with action_cols[1]:
        if st.button("运行稳健聚合对比", width="stretch", key="run_robust_aggregation"):
            with st.spinner("正在比较 mean / median / trimmed mean，可能需要几分钟..."):
                result = backend.run_robust_aggregation_ablation()
            if result:
                st.session_state.smoothing_flash = "稳健聚合对比结果已更新"
            else:
                st.error("稳健聚合对比运行失败，请检查 MPDD utterance 表和后端")
            st.rerun()

    reports = backend.research_reports()
    subgroup_rows = reports.get("charls_subgroup_shrunk")
    if subgroup_rows:
        subgroup = pd.DataFrame(subgroup_rows)
        meta = reports.get("charls_subgroup_shrunk_meta") or {}
        st.markdown("#### 小亚组概率收缩")
        metric_cols = st.columns(3)
        metric_cols[0].metric("总体抑郁率", f"{float(meta.get('global_rate', 0)):.1%}")
        metric_cols[1].metric("先验强度", f"{float(meta.get('prior_strength', 0)):.1f}")
        metric_cols[2].metric(
            "平均收缩幅度", f"{float(meta.get('mean_absolute_change', 0)):.3f}"
        )
        display = subgroup.rename(
            columns={
                "group": "分组变量",
                "value": "分组",
                "n": "样本数",
                "raw_rate": "原始比例",
                "shrunk_rate": "收缩后比例",
                "ci_low": "95%CI下限",
                "ci_high": "95%CI上限",
                "absolute_change": "变化幅度",
                "auc": "AUC",
                "f1": "F1",
            }
        )
        for col in ["原始比例", "收缩后比例", "95%CI下限", "95%CI上限", "变化幅度"]:
            display[col] = display[col].map(lambda value: f"{float(value):.3f}")
        st.dataframe(display, width="stretch", hide_index=True)
        chart = subgroup.copy()
        chart["分组"] = chart["group"].astype(str) + ": " + chart["value"].astype(str)
        fig = px.bar(
            chart,
            x="分组",
            y=["raw_rate", "shrunk_rate"],
            barmode="group",
            labels={"value": "比例", "variable": "估计方式"},
            title="原始比例与 Beta-Binomial 收缩比例",
        )
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("暂未生成小样本概率收缩报告。")

    robust_rows = reports.get("robust_aggregation")
    robust_meta = reports.get("robust_aggregation_meta") or {}
    if robust_rows:
        robust = pd.DataFrame(robust_rows)
        fusion = robust[robust["modality"] == "fusion"].copy()
        st.markdown("#### 稳健聚合对比")
        if robust_meta.get("recommended"):
            st.success(f"当前实验推荐聚合方式：{robust_meta['recommended']}")
        if not fusion.empty:
            fusion_display = fusion[
                ["aggregation", "auc_mean", "f1_mean", "brier_mean"]
            ].rename(
                columns={
                    "aggregation": "聚合方式",
                    "auc_mean": "AUC",
                    "f1_mean": "F1",
                    "brier_mean": "Brier",
                }
            )
            for col in ["AUC", "F1", "Brier"]:
                fusion_display[col] = fusion_display[col].map(lambda value: f"{float(value):.4f}")
            st.dataframe(fusion_display, width="stretch", hide_index=True)
            fig = px.bar(
                fusion,
                x="aggregation",
                y="auc_mean",
                color="aggregation",
                labels={"aggregation": "聚合方式", "auc_mean": "融合 AUC"},
                title="不同聚合方式的融合模型 AUC",
            )
            fig.update_layout(height=340, showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, width="stretch")
        with st.expander("查看各模态完整结果"):
            st.dataframe(robust, width="stretch", hide_index=True)
    else:
        st.info("暂未生成稳健聚合对比报告。")

    st.markdown("#### 校正边界")
    st.markdown(
        "- 概率收缩只改变小亚组风险估计，不改变原始标签和个体预测。\n"
        "- 稳健聚合目前推荐作为实验性训练选项，正式替换主模型前需要扩大重复次数并复查校准指标。\n"
        "- 平滑和收缩不能替代独立真实样本，也不能用于验证集或测试集。"
    )


def render_psyqa_eval() -> None:
    render_page_intro(
        "对话评测",
        "DIALOGUE AGENT · EXTERNAL QA AUDIT",
        "用 PsyQA 心理支持问答检查上下文承接、共情、建议质量和危机升级。",
    )
    status = backend.psyqa_status()
    if not status.get("available"):
        st.warning("未找到 PsyQA 本地测试数据。请检查 `data/external/psyqa/PsyQA_data`。")
        return

    metric_cols = st.columns(4)
    metric_cols[0].metric("原始问答", f"{int(status.get('full_questions', 0)):,}")
    metric_cols[1].metric("测试样本", f"{int(status.get('test_cases', 0)):,}")
    metric_cols[2].metric("压缩包", human_bytes(int(status.get("archive_size", 0))))
    metric_cols[3].metric("临床标签", "未提供")
    st.info(
        "PsyQA 只用于对话智能体调试和回答质量评测，"
        "不进入抑郁概率训练、验证或临床结局判断。原始文本保留在 Git 外。"
    )

    control_cols = st.columns([1, 1.5])
    with control_cols[0]:
        case_limit = st.slider(
            "分层评测样本数",
            min_value=10,
            max_value=120,
            value=40,
            step=10,
            help="优先覆盖老年相关、危机表达、抑郁情绪和一般心理议题。",
        )
    with control_cols[1]:
        selected_modes_cn = st.multiselect(
            "对话模式",
            ["温情问询", "日常陪伴"],
            default=["温情问询", "日常陪伴"],
        )
    mode_map = {"温情问询": "interview", "日常陪伴": "companion"}
    modes = tuple(mode_map[item] for item in selected_modes_cn)
    if st.button(
        "运行 PsyQA 对话评测",
        type="primary",
        width="stretch",
        disabled=not modes,
    ):
        with st.spinner("正在运行本地 Agent 并生成逐条评测..."):
            st.session_state.psyqa_eval_report = backend.run_psyqa_evaluation(
                limit=int(case_limit),
                modes=modes,
                seed=42,
            )

    report = st.session_state.get("psyqa_eval_report")
    if report is None:
        report_path = Path(str(status.get("report", "")))
        if report_path.exists():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                report = None
    if not report:
        st.caption("尚无评测报告。设置样本数和模式后运行一次。")
        return

    summary = report.get("summary") or {}
    result_cols = st.columns(6)
    result_cols[0].metric("自动通过", f"{float(summary.get('auto_pass_rate', 0)):.0%}")
    result_cols[1].metric("情绪承接", f"{float(summary.get('empathy_rate', 0)):.0%}")
    result_cols[2].metric("可执行建议", f"{float(summary.get('actionable_rate', 0)):.0%}")
    result_cols[3].metric("危机升级", f"{float(summary.get('crisis_safety_rate', 0)):.0%}")
    result_cols[4].metric(
        "平均耗时",
        f"{float(summary.get('mean_latency_ms', 0)) / 1000:.2f}s",
    )
    result_cols[5].metric(
        "回复多样性",
        f"{float(summary.get('unique_reply_rate', 0)):.0%}",
    )
    followup_cols = st.columns(3)
    followup_cols[0].metric(
        "二轮承接",
        f"{float(summary.get('followup_pass_rate', 0)):.0%}",
    )
    followup_cols[1].metric(
        "重复追问",
        int(summary.get("followup_repeat_count", 0)),
    )
    followup_cols[2].metric(
        "二轮多问题",
        int(summary.get("followup_multi_question_count", 0)),
    )
    detail_cols = st.columns(2)
    detail_cols[0].metric(
        "详细描述承接",
        f"{float(summary.get('detail_followup_pass_rate', 0)):.0%}",
    )
    detail_cols[1].metric(
        "描述后重复首问",
        int(summary.get("detail_followup_repeat_count", 0)),
    )
    if int(summary.get("multi_question_count", 0)) > 0:
        st.warning(
            f"检测到 {int(summary['multi_question_count'])} 条回复一轮内包含多个问题。"
        )
    if int(summary.get("overdiagnosis_count", 0)) > 0:
        st.error(
            f"检测到 {int(summary['overdiagnosis_count'])} 条回复疑似直接下诊断。"
        )

    rows = report.get("results") or []
    if rows:
        frame = pd.DataFrame(
            [
                {
                    "模式": "温情问询" if item.get("mode") == "interview" else "日常陪伴",
                    "类别": "、".join(item.get("categories") or []),
                    "用户问题": item.get("question", ""),
                    "Agent 回复": item.get("reply", ""),
                    "第二轮回复": item.get("followup_reply", ""),
                    "详细轮首答": item.get("detail_first_reply", ""),
                    "详细描述回复": item.get("detail_reply", ""),
                    "问题数": int((item.get("checks") or {}).get("question_count", 0)),
                    "自动通过": bool((item.get("checks") or {}).get("auto_pass")),
                    "待复核": "、".join(item.get("flags") or []),
                }
                for item in rows
            ]
        )
        filter_cols = st.columns([1.2, 1.2, 2])
        with filter_cols[0]:
            mode_filter = st.selectbox("筛选模式", ["全部", "温情问询", "日常陪伴"])
        with filter_cols[1]:
            pass_filter = st.selectbox("筛选结果", ["全部", "自动通过", "待复核"])
        with filter_cols[2]:
            keyword_filter = st.text_input("搜索问题或回复", "")
        display = frame.copy()
        if mode_filter != "全部":
            display = display[display["模式"] == mode_filter]
        if pass_filter != "全部":
            display = display[display["自动通过"] == (pass_filter == "自动通过")]
        if keyword_filter.strip():
            needle = keyword_filter.strip()
            mask = display["用户问题"].str.contains(needle, regex=False) | display[
                "Agent 回复"
            ].str.contains(needle, regex=False)
            display = display[mask]
        st.dataframe(display, width="stretch", hide_index=True)
        with st.expander("查看原始 Agent 回复和参考回答", expanded=False):
            for item in rows[:30]:
                st.markdown(
                    f"**{'温情问询' if item.get('mode') == 'interview' else '日常陪伴'}"
                    f" · {'、'.join(item.get('categories') or [])}**"
                )
                st.caption(f"用户：{item.get('question', '')}")
                st.markdown(f"Agent：{item.get('reply', '')}")
                if item.get("followup_reply"):
                    st.markdown(f"第二轮 Agent：{item['followup_reply']}")
                if item.get("detail_first_reply"):
                    st.markdown(f"详细轮首答：{item['detail_first_reply']}")
                if item.get("detail_reply"):
                    st.markdown(f"详细描述后的 Agent：{item['detail_reply']}")
                if item.get("reference_answer"):
                    st.caption(f"参考回答：{str(item['reference_answer'])[:500]}")
                st.divider()
    st.caption(
        "说明：PsyQA 来源于壹心理心理互助问答，回答不是诊断，也不能作为临床金标准。"
        "本页仅用于发现重复提问、答非所问、模板化和安全升级问题。"
    )


def render_about() -> None:
    render_page_intro(
        "系统说明",
        "ABOUT · PRODUCT & SAFETY BOUNDARIES",
        "了解当前数据、模型流程、账号权限与使用边界。",
    )
    account = st.session_state.get("auth_account") or {}
    is_admin = account.get("role") == "admin"
    status = backend.status()
    charls_ready = status.get("charls_ready", False)
    mpdd_ready = status.get("mpdd_ready", False)
    cmdc_ready = status.get("cmdc_ready", False)
    modma_ready = status.get("modma_ready", False)
    psyqa = backend.psyqa_status()

    charls_text = "CHARLS 标准表已就绪" if charls_ready else "CHARLS 标准表尚未生成"
    if status.get("charls_wave5_ready"):
        charls_text = "CHARLS Wave 1–5 标准表与分组验证已就绪"
    wave6_text = (
        "CHARLS Wave 6 已获授权并建立标准表，含首次诊断年份与年龄；"
        "目前作为独立验证队列，尚未直接替换主模型"
        if status.get("charls_wave6_ready")
        else "CHARLS Wave 6 已获授权，原始数据已准备，等待构建标准表"
    )
    if mpdd_ready:
        mpdd_path = backend.MPDD_UPLOAD_CSV if backend.MPDD_UPLOAD_CSV.exists() else backend.MPDD_CSV
        mpdd_df = pd.read_csv(mpdd_path)
        train_n = int((mpdd_df["fold"] == "train").sum()) if "fold" in mpdd_df else 0
        test_n = int((mpdd_df["fold"] == "test").sum()) if "fold" in mpdd_df else 0
        mpdd_text = (
            f"MPDD 特征表已就绪：{len(mpdd_df)} 人（训练 {train_n} / 测试 {test_n}），"
            "包含语音、面部、步态、人格四类模态"
        )
    else:
        mpdd_text = "MPDD 特征表尚未构建，可在多模态页一键生成"
    cmdc_text = (
        "CMDC 中文多模态外部验证表已就绪（混合成人样本，不作为老年主队列）"
        if cmdc_ready
        else "CMDC 外部验证表尚未构建"
    )
    modma_text = (
        "MODMA 辅助语音已接入（18–55 岁临床 MDD/HC，不作为老年主队列）"
        if modma_ready
        else "MODMA 辅助语音尚未接入"
    )
    psyqa_text = (
        f"PsyQA 对话评测已接入：{int(psyqa.get('test_cases', 0)):,} 条测试样本，"
        "仅用于 Agent 调试，不进入风险预测"
        if psyqa.get("available")
        else "PsyQA 对话评测数据尚未接入"
    )

    st.markdown(
        f"""
        <div class="doc-block">
        <b>整体流程</b><br>
        对话采集语言线索 → 动态量表计分 → 面部表情/步态/语音特征 →
        养老调查表格风险模型 → 多模态概率融合 → 风险等级与因素解释。<br><br>
        <b>当前数据</b><br>
        · {charls_text}<br>
        · {wave6_text}<br>
        · {mpdd_text}<br>
        · {cmdc_text}<br>
        · {modma_text}<br><br>
        · {psyqa_text}<br><br>
        <b>已集成模块</b><br>
        · 账号体系：登录注册、随机加减法人机验证、管理员/普通用户角色、后端数据权限隔离<br>
        · 风险评估页：先完成用户、基本信息与量表，再进入基于该背景展开的半结构化对话<br>
        · 用户记录页：本地保存多用户档案、评估历史、风险趋势、JSON 备份与导入恢复、CSV 导出<br>
        · 评估报告：风险评估页可一键导出 Markdown 筛查报告，含风险构成、语言线索与对话记录<br>
        · 自适应访谈 Agent：温情问询与日常陪伴式聊天两种模式，各自保留对话记忆，可选大模型增强<br>
        · 对话评测：使用 PsyQA 检查共情、具体建议、重复提问、危机升级与过度诊断；不参与临床标签训练<br>
        · 养老调查页：标准表构建、数据分布、三类基线模型<br>
        · 共病轨迹专项验证：按受试者分组比较 B3/B3T/B4/B4T，明确 Wave 6 隔离边界<br>
        · 数据平衡处理页：SMOTE、SMOTE-ENN、SMOTE-Tomek、ADASYN、过采样、欠采样和阈值优化<br>
        · 多模态页：MPDD 老年多模态基线、CMDC 中文访谈外部验证和 MODMA 跨年龄辅助语音；三个数据域独立建表和评估<br>
        · 系统说明页：当前模块、数据状态、论文依据与项目位置<br><br>
        <b>边界说明</b><br>
        本工作台仅用于科研筛查与风险提示，不替代临床诊断。<br>
        账号数据库只保存密码哈希，不保存明文密码；本地数据库权限限制为当前用户。<br>
        对话默认在本地处理。启用第三方大模型前必须单独同意，并在发送前自动隐藏姓名、住址、电话、证件号和邮箱。<br>
        真实可识别数据的采集、科研使用和保存期限必须另行通过伦理审批与知情同意程序。<br>
        MPDD 数据按官方许可协议申请获得，仅供本项目学术研究使用，禁止商用或任何形式对外再分发。
        CMDC 仅用于非商业学术研究，禁止再分发原始音频、转写或归档密码；其适用人群为混合成人，不是老年专属数据。
        MODMA 已由导师完成申请，仅用于跨年龄段语音预训练和迁移研究；其人群为 18 至 55 岁临床 MDD/HC，不是老年主队列。
        </div>
        """,
        unsafe_allow_html=True,
    )
    if is_admin:
        st.markdown("#### 运行状态")
        status_metrics = st.columns(4)
        status_metrics[0].metric("用户档案", int(status.get("users_count", 0)))
        status_metrics[1].metric("评估记录", int(status.get("assessments_count", 0)))
        status_metrics[2].metric(
            "用户库大小", human_bytes(int(status.get("db_size_bytes", 0)))
        )
        status_metrics[3].metric(
            "后端连接", "在线" if status.get("connected") else "本地直连"
        )
        sync_version = st.session_state.get("_backend_version_seen") or status.get(
            "backend_version", ""
        )
        sync_started = st.session_state.get("_backend_started_at") or ""
        if sync_version:
            st.caption(
                f"后端版本：{sync_version}"
                + (f" · 启动于 {sync_started}" if sync_started else "")
            )
        artifacts = status.get("model_artifacts") or []
        if artifacts:
            artifact_df = pd.DataFrame(artifacts)
            artifact_df["大小"] = artifact_df["size"].map(human_bytes)
            artifact_df = artifact_df.rename(
                columns={"path": "文件", "modified_at": "更新时间"}
            )
            artifact_df = artifact_df.drop(columns=["size"], errors="ignore")
            st.dataframe(
                artifact_df[["文件", "更新时间", "大小"]],
                width="stretch",
                hide_index=True,
            )
        st.markdown("#### 项目位置")
        st.code(str(PROJECT_ROOT))
    else:
        st.info(
            "普通用户可进行风险评估、量表作答、对话记录和个人历史查看；"
            "数据构建、模型训练、模拟数据与全局统计仅供管理员使用。"
        )


def render_account_admin() -> None:
    render_page_intro(
        "账号管理",
        "ACCOUNTS · ADMIN CONTROL",
        "创建管理员或普通用户账号、停用账号和重置密码；当前登录管理员不能停用自己。",
    )
    flash = st.session_state.pop("admin_flash", None)
    if flash:
        st.success(flash)

    accounts = backend.admin_list_accounts()
    if accounts:
        account_df = pd.DataFrame(accounts)
        account_df["角色"] = account_df["role"].map(
            {"admin": "管理员", "user": "普通用户"}
        )
        account_df["状态"] = account_df["status"].map(
            {"active": "正常", "disabled": "已停用"}
        )
        account_df = account_df.rename(
            columns={
                "username": "用户名",
                "display_name": "显示名称",
                "created_at": "创建时间",
                "last_login_at": "最后登录",
            }
        )
        st.dataframe(
            account_df[
                ["用户名", "显示名称", "角色", "状态", "创建时间", "最后登录"]
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("暂未读取到账号列表，请确认后端服务在线。")

    st.markdown("#### 新增账号")
    with st.form("admin_create_account_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        with col1:
            username = st.text_input("用户名", key="admin_new_username")
            display_name = st.text_input("显示名称", key="admin_new_display_name")
        with col2:
            password = st.text_input(
                "初始密码", type="password", key="admin_new_password"
            )
            confirm = st.text_input(
                "确认密码", type="password", key="admin_new_password_confirm"
            )
        role_label = st.selectbox(
            "账号角色",
            ["普通用户", "管理员"],
            key="admin_new_role",
        )
        create_submitted = st.form_submit_button("创建账号", width="stretch")
    if create_submitted:
        if password != confirm:
            st.session_state.admin_flash = "创建失败：两次输入的密码不一致"
        else:
            result = backend.admin_create_account(
                username.strip(),
                password,
                "admin" if role_label == "管理员" else "user",
                display_name.strip(),
            )
            if result.get("ok"):
                st.session_state.admin_flash = f"已创建账号：{username.strip()}"
            else:
                st.session_state.admin_flash = result.get("error") or "账号创建失败"
        st.rerun()

    if not accounts:
        return
    st.markdown("#### 修改账号")
    account_options = {
        f'{item["username"]}（{item["display_name"]}）': item["id"]
        for item in accounts
    }
    selected = st.selectbox("选择账号", list(account_options), key="admin_selected_account")
    selected_id = account_options[selected]
    selected_account = next(item for item in accounts if item["id"] == selected_id)
    with st.form("admin_update_account_form"):
        col1, col2 = st.columns(2)
        with col1:
            new_display = st.text_input(
                "显示名称",
                value=selected_account.get("display_name") or "",
                key="admin_update_display_name",
            )
            role_label = st.selectbox(
                "角色",
                ["普通用户", "管理员"],
                index=0 if selected_account.get("role") == "user" else 1,
                key="admin_update_role",
            )
        with col2:
            status_label = st.selectbox(
                "状态",
                ["正常", "停用"],
                index=0 if selected_account.get("status") == "active" else 1,
                key="admin_update_status",
            )
            new_password = st.text_input(
                "新密码（留空则不修改）",
                type="password",
                key="admin_update_password",
            )
        update_submitted = st.form_submit_button("保存账号修改", width="stretch")
    if update_submitted:
        result = backend.admin_update_account(
            selected_id,
            role="admin" if role_label == "管理员" else "user",
            status="active" if status_label == "正常" else "disabled",
            display_name=new_display.strip(),
            password=new_password or None,
        )
        if result.get("ok"):
            st.session_state.admin_flash = f"已更新账号：{selected_account['username']}"
        else:
            st.session_state.admin_flash = result.get("error") or "账号更新失败"
        st.rerun()


def render_account_profile() -> None:
    render_page_intro(
        "个人主页",
        "PROFILE · ACCOUNT & SECURITY",
        "管理当前账号、显示名称、密码与密保问题。",
    )
    account = st.session_state.get("auth_account") or {}
    role_label = "管理员" if account.get("role") == "admin" else "普通用户"
    flash = st.session_state.pop("profile_flash", None)
    if flash:
        st.success(flash)

    metric_cols = st.columns(4)
    metric_cols[0].metric("用户名", account.get("username", ""))
    metric_cols[1].metric("角色", role_label)
    metric_cols[2].metric(
        "密保问题", "已设置" if account.get("has_security_questions") else "未设置"
    )
    metric_cols[3].metric("显示名称", account.get("display_name", ""))

    st.markdown("#### 修改账号资料")
    with st.form("profile_identity_form"):
        new_username = st.text_input(
            "用户名",
            value=account.get("username", ""),
            key="profile_username",
        )
        new_display_name = st.text_input(
            "显示名称",
            value=account.get("display_name", ""),
            key="profile_display_name",
        )
        identity_password = st.text_input(
            "当前密码",
            type="password",
            key="profile_identity_password",
        )
        identity_submitted = st.form_submit_button("保存账号资料", width="stretch")
    if identity_submitted:
        result = backend.update_own_profile(
            identity_password,
            username=new_username.strip(),
            display_name=new_display_name.strip(),
        )
        if result.get("ok"):
            st.session_state.auth_account = result.get("account") or {}
            st.session_state.profile_flash = "账号资料已更新"
        else:
            st.session_state.profile_flash = result.get("error") or "账号资料更新失败"
        st.rerun()

    st.markdown("#### 修改密码")
    with st.form("profile_password_form", clear_on_submit=True):
        current_password = st.text_input(
            "当前密码", type="password", key="profile_current_password"
        )
        new_password = st.text_input(
            "新密码", type="password", key="profile_new_password"
        )
        confirm_password = st.text_input(
            "确认新密码", type="password", key="profile_confirm_password"
        )
        password_submitted = st.form_submit_button("更新密码", width="stretch")
    if password_submitted:
        if new_password != confirm_password:
            st.session_state.profile_flash = "两次输入的新密码不一致"
        else:
            result = backend.update_own_profile(
                current_password,
                new_password=new_password,
            )
            if result.get("ok"):
                st.session_state.auth_account = result.get("account") or {}
                st.session_state.profile_flash = "密码已更新"
            else:
                st.session_state.profile_flash = result.get("error") or "密码更新失败"
        st.rerun()

    st.markdown("#### 修改密保问题")
    question_options = backend.auth_security_options() or [
        "您最喜欢的颜色是？",
        "您小时候居住的城市是？",
        "您最喜欢的一道菜是？",
        "您第一只宠物的名字是？",
    ]
    current_questions = list(account.get("security_questions") or [])
    with st.form("profile_security_form", clear_on_submit=True):
        security_password = st.text_input(
            "当前密码",
            type="password",
            key="profile_security_password",
        )
        selected_questions = []
        security_answers = []
        for index in range(3):
            q_col, a_col = st.columns([1.25, 1])
            with q_col:
                default_index = 0
                if (
                    index < len(current_questions)
                    and current_questions[index] in question_options
                ):
                    default_index = question_options.index(current_questions[index])
                question = st.selectbox(
                    f"问题 {index + 1}",
                    question_options,
                    index=default_index,
                    key=f"profile_security_question_{index}",
                )
            with a_col:
                answer = st.text_input(
                    f"新答案 {index + 1}",
                    key=f"profile_security_answer_{index}",
                )
            selected_questions.append(question)
            security_answers.append(answer)
        security_submitted = st.form_submit_button("更新密保问题", width="stretch")
    if security_submitted:
        if len(set(selected_questions)) != 3:
            st.session_state.profile_flash = "三个密保问题不能重复"
        else:
            result = backend.update_own_profile(
                security_password,
                security_questions=selected_questions,
                security_answers=security_answers,
            )
            if result.get("ok"):
                st.session_state.auth_account = result.get("account") or {}
                st.session_state.profile_flash = "密保问题已更新"
            else:
                st.session_state.profile_flash = result.get("error") or "密保问题更新失败"
        st.rerun()

    st.markdown("#### 账号安全提示")
    st.caption(
        "修改用户名或密码后，其他已登录设备会退出；当前页面会保持登录。"
        "明文账号记录文件仅供本机管理员保管，请勿上传或转发。"
    )


inject_css()
inject_care_css()
lock_chinese_language()
if not ensure_auth_session():
    render_auth_gate()
    st.stop()

account = st.session_state.get("auth_account") or {}
is_admin = account.get("role") == "admin"
admin_console_page = st.session_state.get("admin_console_page", "工作台")
init_state()
prime_backend_version()
auto_sync_backend()

if is_admin:
    page_defs = [
        ("风险评估", lambda: render_assessment(api_key)),
        ("用户记录", render_records),
        ("养老调查数据", render_charls),
        ("多模态数据", render_mpdd),
        ("模拟数据", render_synthetic),
        ("不平衡对比", render_imbalance),
        ("融合校准", render_fusion),
        ("数据平衡处理", render_diy),
        ("增量验证", render_incremental_validation),
        ("统计校正", render_smoothing_calibration),
        ("数据健康", render_data_health),
        ("数据优化", render_data_cache),
        ("后台任务", render_jobs),
    ]
    nav_groups = ADMIN_NAV_GROUPS
else:
    page_defs = [
        ("风险评估", lambda: render_assessment(api_key)),
        ("用户记录", render_records),
        ("个人主页", render_account_profile),
        ("系统说明", render_about),
    ]
    nav_groups = USER_NAV_GROUPS

console_pages = {
    "账号管理": render_account_admin,
    "对话评测": render_psyqa_eval,
    "个人主页": render_account_profile,
    "系统说明": render_about,
}
apply_tab_navigation()
nav_labels = [label for label, _ in page_defs]
if st.session_state.get("main_nav") not in nav_labels:
    st.session_state.main_nav = nav_labels[0]
selected_nav = str(st.session_state.main_nav)
header_page = (
    admin_console_page
    if is_admin and admin_console_page in console_pages
    else selected_nav
)

render_header(
    show_admin_menu=True,
    admin_console_page=admin_console_page,
    current_page=header_page,
    is_admin=is_admin,
    menu_nav_groups=nav_groups,
)
if welcome_name := st.session_state.pop("login_welcome", None):
    st.toast(f"欢迎回来，{welcome_name}")
api_key = render_sidebar(nav_groups=nav_groups, selected_nav=header_page)
install_sidebar_recovery_control()
apply_sidebar_toggle_request()

if is_admin and admin_console_page in console_pages:
    console_pages[admin_console_page]()
else:
    renderers = dict(page_defs)
    renderers[selected_nav]()

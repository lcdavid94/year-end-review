#!/usr/bin/env python3
"""
Theme & localization loader for 《年终述职》 (Year-End Review 27-card workplace game).

Loads themes/zh.json as the single source of truth for:
- meta: title, subtitle, lobby backstory, default human name, default CPUs, pixel-icon flag
- cards: all 27 card definitions (canonical card_ids + Chinese names/texts/flavors)
- referee: setting intro, banter instruction, and fallback banter lines (referee prompts stay in English)
- engine: format templates for status banners, public log, private notes, round/match results
- ui: frontend labels, buttons, badges, tooltips, speech bubbles, and modals
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
THEMES_DIR = ROOT_DIR / "themes"
DEFAULT_THEME = "zh"

_THEME_CACHE: dict[str, dict[str, Any]] = {}
_CATALOG_CACHE: dict[str, dict[str, dict[str, Any]]] = {}
_THEME_IDS_CACHE: tuple[str, ...] | None = None


def _theme_ids() -> tuple[str, ...]:
    # Themes ship with the app and don't change at runtime; scanning the directory on every
    # normalize_theme() call (thousands per match) dominated runtime, so scan once.
    global _THEME_IDS_CACHE
    if _THEME_IDS_CACHE is None:
        ids = sorted(p.stem for p in THEMES_DIR.glob("*.json")) if THEMES_DIR.exists() else []
        if DEFAULT_THEME in ids:
            ids.remove(DEFAULT_THEME)
            ids.insert(0, DEFAULT_THEME)
        _THEME_IDS_CACHE = tuple(ids or [DEFAULT_THEME])
    return _THEME_IDS_CACHE


def available_theme_ids() -> list[str]:
    return list(_theme_ids())


def normalize_theme(theme_id: str | None) -> str:
    return theme_id if theme_id in _theme_ids() else DEFAULT_THEME


def load_theme(theme_id: str | None = None) -> dict[str, Any]:
    tid = normalize_theme(theme_id)
    if tid not in _THEME_CACHE:
        path = THEMES_DIR / f"{tid}.json"
        with path.open("r", encoding="utf-8") as f:
            _THEME_CACHE[tid] = json.load(f)
    return _THEME_CACHE[tid]


def get_catalog(theme_id: str | None = None) -> dict[str, dict[str, Any]]:
    tid = normalize_theme(theme_id)
    if tid not in _CATALOG_CACHE:
        theme = load_theme(tid)
        _CATALOG_CACHE[tid] = {c["id"]: c for c in theme["cards"]}
    return _CATALOG_CACHE[tid]


def get_theme_frontend_bundle(theme_id: str) -> dict[str, Any]:
    theme = load_theme(theme_id)
    return {
        "id": theme["id"],
        "meta": theme["meta"],
        "ui": theme["ui"],
        "catalog": get_catalog(theme_id),
    }


def get_all_themes_payload() -> dict[str, dict[str, Any]]:
    return {tid: get_theme_frontend_bundle(tid) for tid in available_theme_ids()}


def t(theme_id: str | None, key: str, **kwargs: Any) -> str:
    theme = load_theme(theme_id)
    template = theme["engine"][key]
    return template.format(**kwargs) if kwargs else template

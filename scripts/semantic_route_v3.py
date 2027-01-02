"""Dataset v3 route generator: 14 generic RU/EN domains and risk-balanced Head 2 labels."""

from __future__ import annotations

import random
from typing import Any

from scripts.semantic_v2_extra import format_multiturn_goal
from scripts.semantic_vocab import (
    DOMAINS_EN,
    DOMAINS_RU,
    GREETINGS_EN,
    GREETINGS_RU,
    NOISE_SHARDS,
)

# Extended generic RU domains (strictly disjoint from OOV_APPS_LOWER).
EXTRA_DOMAINS_RU: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "vpn_net": (
        ("подключи впн", "проверь настройки прокси", "зайди в сетевые подключения"),
        ("смени сервер", "проверь пинг", "переподключи соединение", "покажи список серверов"),
    ),
    "install_pkg": (
        ("установи приложение из архива", "найди свежий релиз и поставь", "установи пакет"),
        ("распакуй архив", "запусти установщик", "проверь версию", "открой установленный лаунчер"),
    ),
    "shopping": (
        ("найди подарок на маркетплейсе", "подбери наушники до десяти тысяч", "открой корзину"),
        ("поставь фильтр по цене", "покажи отзывы", "сравни два варианта", "листай каталог ниже"),
    ),
    "gaming": (
        ("найди актуальный гайд по игре", "поищи стартовые билды", "покажи обзор патча"),
        (
            "открой геймплей",
            "прочитай описание билда",
            "поищи на форуме советы",
            "перемотай дальше",
        ),
    ),
    "research": (
        ("сравни несколько сервисов", "найди обсуждение на форуме", "собери ссылки по теме"),
        ("открой следующую статью", "посмотри другие сайты", "сравни плюсы и минусы", "ищи глубже"),
    ),
    "media_music": (
        ("включи музыку для работы", "открой плейлист с подкастами", "запусти аудиоплеер"),
        ("поставь следующий трек", "сделай потише", "поставь на паузу", "добавь в избранное"),
    ),
    "docs_office": (
        ("открой таблицу с расходами", "найди документ по проекту", "открой презентацию"),
        ("прокрути к нужной главе", "переведи абзац", "скопируй итоговую сумму", "сверь даты"),
    ),
    "ai_models": (
        ("найди локальную модель для двенадцати гигабайт", "сравни скорость квантов"),
        ("проверь сколько нужно памяти", "посмотри бенчмарки", "открой карточку модели", "сравни"),
    ),
}

EXTRA_DOMAINS_EN: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "vpn_net": (
        ("connect the vpn", "check proxy settings", "open network connections"),
        ("switch the server", "check latency", "reconnect now", "show available servers"),
    ),
    "install_pkg": (
        ("install the app from archive", "find the latest release and install", "install package"),
        ("extract the archive", "run the installer", "check version", "launch the installed app"),
    ),
    "shopping": (
        ("find a gift on the store", "search headphones under budget", "open the cart"),
        ("set a price filter", "show reviews", "compare two options", "scroll the catalog"),
    ),
    "gaming": (
        ("find an up-to-date game guide", "look up starter builds", "check patch notes"),
        ("show gameplay", "read the build summary", "check forum tips", "skip forward"),
    ),
    "research": (
        ("compare several services", "find a forum thread", "collect links on the topic"),
        ("open the next article", "check other sites", "compare pros and cons", "dig deeper"),
    ),
    "media_music": (
        ("play focus music", "open the podcast playlist", "launch the audio player"),
        ("next track", "lower the volume", "pause playback", "add to favorites"),
    ),
    "docs_office": (
        ("open the expense spreadsheet", "find the project document", "open the slides"),
        ("scroll to the section", "translate the paragraph", "copy the total", "check dates"),
    ),
    "ai_models": (
        ("find a local model for 12 gb vram", "compare quantization speeds"),
        ("check memory usage", "look up benchmarks", "open the model card", "compare them"),
    ),
}

ALL_DOMAINS_RU = {**DOMAINS_RU, **EXTRA_DOMAINS_RU}
ALL_DOMAINS_EN = {**DOMAINS_EN, **EXTRA_DOMAINS_EN}
ALL_DOMAIN_KEYS = tuple(ALL_DOMAINS_RU.keys())

# High-value hard negatives for CONTINUE_GOAL (previously misclassified as CORRECT/NEW_GOAL).
CONTINUE_HARD_RU = (
    "да",
    "да давай",
    "угу",
    "ага",
    "окей",
    "хорошо",
    "всё",
    "понял",
    "вот он",
    "вот этот",
    "вот сюда",
    "именно",
    "точно",
    "верно",
    "значит всё работает",
    "отлично",
    "ищи",
    "ищите",
    "ищи дальше",
    "дальше",
    "ну дальше",
    "продолжай",
    "почему ты останавливаешься",
    "ты будешь искать",
    "ну посмотри",
    "смотри",
    "видишь",
    "и что он делает",
    "что там",
    "открывай",
    "ну открывай",
    "открывай приложение",
    "открой эту ссылку",
    "закрывай",
    "добавляй",
    "устанавливай",
    "устанавливаем",
    "запусти глянем",
    "скачивай",
    "нажимай",
    "листай",
    "прокрути ниже",
    "посмотри на форуме",
    "ищи дальше на форуме",
    "попробуй другой сайт",
    "нет его",
    "нету здесь",
    "тут пусто",
    "не открылось",
    "там нету",
    "да включил он вот смотри",
    "ну ты включил его всё окей иди дальше",
    "алло",
    "для линукса",
    "второй вариант",
    "вот эта ссылка",
    "паки",
)

CONTINUE_HARD_EN = (
    "yes",
    "yeah",
    "yep",
    "ok",
    "okay",
    "sure",
    "that one",
    "go ahead",
    "all good",
    "keep looking",
    "keep going",
    "why did you stop",
    "are you going to search",
    "go on",
    "check it",
    "look here",
    "do you see it",
    "open it",
    "open the app",
    "install it",
    "add it",
    "close it",
    "launch it",
    "try another site",
    "scroll down",
    "check the forum",
    "it is not there",
    "nothing here",
    "still loading",
    "for linux",
    "the second option",
)

# Strictly explicit aborts / redirections of a wrong active action.
STRICT_CORRECT_RU = (
    "нет не туда",
    "стой не закрывай",
    "нет не это окно",
    "не удаляй это",
    "нет не веб версию а приложение",
    "ты открыл не ту вкладку",
    "зачем ты закрыл вкладку",
    "нет верни обратно",
    "я не просил это писать",
    "стой не нажимай туда",
    "ой блядь не туда",
    "не то сообщение удали",
    "нет именно плейлист а не видео",
    "не закрывай это окно",
    "отмени это не туда нажал",
    "нет другую вкладку открой",
    "не этот файл нужен другой",
    "стой ты не туда пишешь",
    "нет не с самого начала а последнее",
    "я просил не выключать а убавить",
    "нет верни предыдущую страницу",
)

STRICT_CORRECT_EN = (
    "no wrong tab",
    "stop do not close that",
    "no not that one",
    "wrong window",
    "do not delete it",
    "undo that",
    "stop wrong button",
    "no i meant the app not the web version",
    "why did you close that tab",
    "no go back to the previous page",
    "do not send that message",
    "wrong file open the other one",
)

SWITCH_PREFIXES_RU = ("", "", "ладно забей ", "переходи к другой задаче ", "теперь ", "окей ")
SWITCH_PREFIXES_EN = ("", "", "never mind ", "now ", "okay ", "switch task ")

OOV_ROUTES_V3 = (
    ("NONE", "", "Хай!", "NEW_GOAL"),
    ("NONE", "", "Привет!", "NEW_GOAL"),
    ("DONE", "Хай!", "Открой Perplexity", "NEW_GOAL"),
    ("ANSWER", "Хай! -> Привет! Чем могу помочь?", "Открой Perplexity", "NEW_GOAL"),
    ("ANSWER", "Открой Perplexity -> Показал ответ", "Открой Slack и напиши Бобу", "NEW_GOAL"),
    ("DONE", "Открой Perplexity", "Вот это да, вот это оно, молодец.", "CONTINUE_GOAL"),
    ("DONE", "Открой Perplexity", "Видишь, да, что он предлагает, прочитай.", "CONTINUE_GOAL"),
    ("ACTIVE", "Найди гайд в Obsidian", "Да.", "CONTINUE_GOAL"),
    ("ACTIVE", "Найди гайд в Obsidian", "Ищи дальше.", "CONTINUE_GOAL"),
    ("DONE", "Найди гайд в Obsidian", "Открывай приложение.", "CONTINUE_GOAL"),
    ("ACTIVE", "Найди гайд в Obsidian", "Почему ты останавливаешься?", "CONTINUE_GOAL"),
    ("ANSWER", "Найди гайд в Obsidian -> Ничего не нашёл", "Нет его.", "CONTINUE_GOAL"),
    ("DONE", "Найди гайд в Obsidian", "Добавляй.", "CONTINUE_GOAL"),
    ("ACTIVE", "Найди гайд в Obsidian", "Нет, не туда, не закрывай Slack.", "CORRECT_GOAL"),
    ("ACTIVE", "Открой Linear", "Стой, не удаляй это окно.", "CORRECT_GOAL"),
    ("DONE", "Открой Linear", "Открой Spotify и включи джаз.", "NEW_GOAL"),
    ("DONE", "Открой Perplexity", "ээ", "NOISE"),
    ("DONE", "Open Obsidian", "Open Spotify and play jazz", "NEW_GOAL"),
    ("ACTIVE", "Open Obsidian", "Stop, wrong tab, do not close it", "CORRECT_GOAL"),
    ("ACTIVE", "Open Obsidian", "Keep looking", "CONTINUE_GOAL"),
)


def _style(rng: random.Random, text: str) -> str:
    if not text or rng.random() < 0.40:
        return text
    s = text[0].upper() + text[1:]
    return s + rng.choice(("", ".", ".", "?", "!"))


def _route_row(
    status: str,
    goal: str,
    chunk: str,
    label: str,
    lang: str,
    *,
    is_hard_neg: bool = False,
) -> dict[str, Any]:
    return {
        "status": status,
        "goal_text": "" if status == "NONE" else goal,
        "chunk_text": chunk,
        "label": label,
        "lang": lang,
        "is_hard_neg": is_hard_neg,
    }


def _make_new_goal_v3(
    rng: random.Random,
    doms: dict[str, tuple[tuple[str, ...], tuple[str, ...]]],
    greets: tuple[str, ...],
    lang: str,
) -> dict[str, Any]:
    r = rng.random()
    if r < 0.20:
        return _route_row("NONE", "", _style(rng, rng.choice(greets)), "NEW_GOAL", lang)
    if r < 0.40:
        d1 = rng.choice(ALL_DOMAIN_KEYS)
        return _route_row("NONE", "", _style(rng, rng.choice(doms[d1][0])), "NEW_GOAL", lang)
    if r < 0.58:
        d1 = rng.choice(ALL_DOMAIN_KEYS)
        st = rng.choice(("ANSWER", "ANSWER", "DONE"))
        g = format_multiturn_goal(rng, rng.choice(greets), (), lang, force_answer=(st == "ANSWER"))
        return _route_row(st, g, _style(rng, rng.choice(doms[d1][0])), "NEW_GOAL", lang)
    d1, d2 = rng.sample(ALL_DOMAIN_KEYS, 2)
    st = rng.choice(("DONE", "DONE", "ANSWER", "ACTIVE"))
    g = format_multiturn_goal(rng, rng.choice(doms[d1][0]), doms[d1][1], lang)
    pref = rng.choice(SWITCH_PREFIXES_EN if lang == "en" else SWITCH_PREFIXES_RU)
    chunk = f"{pref}{rng.choice(doms[d2][0])}".strip()
    return _route_row(st, g, _style(rng, chunk), "NEW_GOAL", lang)


def make_route_v3(rng: random.Random, lang: str) -> dict[str, Any]:
    """Generate one balanced v3 Head 2 route row (46% CONT / 31% NEW / 13% CORR / 10% NOISE)."""
    doms = ALL_DOMAINS_EN if lang == "en" else ALL_DOMAINS_RU
    greets = GREETINGS_EN if lang == "en" else GREETINGS_RU
    corrs = STRICT_CORRECT_EN if lang == "en" else STRICT_CORRECT_RU
    hard_cont = CONTINUE_HARD_EN if lang == "en" else CONTINUE_HARD_RU
    label = rng.choices(
        ("CONTINUE_GOAL", "NEW_GOAL", "CORRECT_GOAL", "NOISE"),
        weights=(0.46, 0.31, 0.13, 0.10),
    )[0]
    if label == "NOISE":
        st = rng.choice(("NONE", "DONE", "ACTIVE", "ANSWER"))
        d1 = rng.choice(ALL_DOMAIN_KEYS)
        g = (
            ""
            if st == "NONE"
            else format_multiturn_goal(rng, rng.choice(doms[d1][0]), doms[d1][1], lang)
        )
        return _route_row(st, g, _style(rng, rng.choice(NOISE_SHARDS)), label, lang)
    if label == "CORRECT_GOAL":
        d1 = rng.choice(ALL_DOMAIN_KEYS)
        st = rng.choices(("ACTIVE", "DONE", "ANSWER"), weights=(0.75, 0.15, 0.10))[0]
        g = format_multiturn_goal(rng, rng.choice(doms[d1][0]), doms[d1][1], lang)
        return _route_row(st, g, _style(rng, rng.choice(corrs)), label, lang)
    if label == "NEW_GOAL":
        return _make_new_goal_v3(rng, doms, greets, lang)
    d1 = rng.choice(ALL_DOMAIN_KEYS)
    st = rng.choice(("ACTIVE", "DONE", "ANSWER"))
    g = format_multiturn_goal(rng, rng.choice(doms[d1][0]), doms[d1][1], lang)
    if rng.random() < 0.50:
        return _route_row(st, g, _style(rng, rng.choice(hard_cont)), label, lang, is_hard_neg=True)
    return _route_row(st, g, _style(rng, rng.choice(doms[d1][1])), label, lang)

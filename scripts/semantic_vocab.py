"""High-diversity TRAIN vocabulary and strictly disjoint OOV evaluation set."""

from __future__ import annotations

# fmt: off
# Strictly held-out words: ASSERTED absent from split_train.jsonl & route_train.jsonl!
OOV_APPS_LOWER = frozenset({
    "perplexity", "linear", "obsidian", "slack", "notion", "figma", "spotify",
    "twitch", "blender", "калькулятор", "календарь", "почта",
    "твич", "стим", "дискорд", "бэтмен", "робин", "batman", "robin",
    "дима", "диме", "кирилл", "кириллу", "bob", "sarah",
})

TRAIN_VERBS_RU = (
    "открой", "зайди в", "зайди на", "перейди на", "перейди в", "найди",
    "поищи", "покажи", "включи", "запусти", "поставь", "закрой", "убери",
    "удали", "сотри", "прочитай", "проверь", "посмотри", "полистай",
    "прокрути", "обнови", "переведи", "напиши", "отправь", "скажи",
    "сверни", "разверни", "переключи", "переключись на", "нажми на",
    "кликни на", "выбери", "скопируй", "вставь", "сохрани", "загугли",
    "открываем", "заходим в", "переходим на", "ищем", "включаем", "закрываем",
    "удаляем", "читаем", "проверяем", "обновляем", "переводим", "листаем",
    "расскажи про", "объясни", "сравни", "посчитай", "добавь", "уменьши",
    "увеличь", "выключи", "загрузи", "скачай", "останови", "продолжи",
)

TRAIN_APPS_RU = (
    "ютуб", "телеграм", "браузер", "хром", "фаерфокс", "реддит", "гитхаб",
    "терминал", "проводник", "блокнот", "редактор", "архив", "таблицу",
    "документ", "презентацию", "вкладку", "окно", "чат", "канал", "профиль",
    "настройки", "историю", "закладки", "загрузки", "подписки", "плейлист",
    "видео", "музыку", "подкаст", "новость", "статью", "пост", "комментарии",
    "поиск", "ленту", "форум", "папку", "файл", "проект", "сервер", "сайт",
    "меню", "уведомления", "главную", "картинку", "слайд", "запись", "заметку",
    "инструкцию", "список", "раздел", "страницу", "диалог", "переписку",
    "youtube", "telegram", "chrome", "firefox", "reddit", "github", "vscode",
    "docker", "linux", "ubuntu", "python", "rust", "cuda", "basalt", "qwen",
)

TRAIN_MODS_RU = (
    "пожалуйста", "быстро", "сразу", "прямо сейчас", "обратно", "назад",
    "вперёд", "ниже", "выше", "вверх", "вниз", "до конца", "на весь экран",
    "в новой вкладке", "в этом окне", "на русском", "на английском",
    "последнюю", "первую", "вторую", "следующую", "прошлую", "новую",
)

TRAIN_NAMES_RU = (
    "артёму", "алексею", "сергею", "андрею", "ивану", "максиму",
    "маме", "брату", "коллеге", "другу", "денису", "антону", "олегу",
)

TRAIN_VERBS_EN = (
    "open", "go to", "switch to", "jump to", "search", "find", "look up",
    "show", "play", "start", "launch", "close", "remove", "delete", "read",
    "check", "inspect", "scroll", "refresh", "reload", "translate", "write",
    "send", "tell", "minimize", "maximize", "click", "select", "copy",
    "paste", "save", "download", "pause", "resume", "stop", "compare",
    "explain", "summarize", "add", "lower", "raise", "mute", "turn off",
)

TRAIN_APPS_EN = (
    "youtube", "telegram", "chrome", "firefox", "reddit", "github", "terminal",
    "browser", "editor", "notebook", "spreadsheet", "document", "tab", "window",
    "chat", "channel", "profile", "settings", "history", "bookmarks", "downloads",
    "subscriptions", "playlist", "video", "music", "podcast", "article", "post",
    "comments", "search", "feed", "forum", "folder", "file", "project", "server",
    "website", "menu", "notifications", "home page", "image", "slide", "notes",
    "docker", "linux", "python", "rust", "vscode", "cuda", "qwen",
)

TRAIN_MODS_EN = (
    "please", "right now", "back", "forward", "down", "up", "to the top",
    "to the bottom", "fullscreen", "in a new tab", "in this window",
    "in russian", "in english", "the last one", "the first one", "the next one",
)

TRAIN_NAMES_EN = ("artem", "alex", "mike", "john", "anna", "kate", "dave", "tom", "emma")

TRAIN_LEADINS_RU = (
    "слушай", "короче", "ладно", "так", "окей", "ну", "давай", "смотри",
    "чувак", "эй", "а ну", "ну-ка", "погоди", "блядь", "ой блядь", "ну блядь",
)
TRAIN_LEADINS_EN = ("hey", "okay", "alright", "so", "well", "listen", "look", "yo", "uh", "fuck")

TRAIN_COMPOUNDS_RU = (
    "том и джерри", "хлеб и масло", "плюсы и минусы", "питон и раст",
    "звука и микрофона", "фото и видео", "дату и время", "вопросы и ответы",
    "вход и выход", "тест и отладка", "фронт и бэк", "сервер и клиент",
    "любовь и голуби", "война и мир", "день и ночь", "риск и прибыль",
    "книг и тетрадей", "планом и бюджетом", "квен и ламу", "масштаб и скорость",
)
TRAIN_COMPOUNDS_EN = (
    "tom and jerry", "rock and roll", "bread and butter", "pros and cons",
    "python and rust", "sound and microphone", "photos and videos", "date and time",
    "questions and answers", "input and output", "client and server",
    "black and white", "fast and furious", "cats and dogs", "salt and pepper",
)

TRAIN_MSG_BODIES_RU = (
    "что он идёт", "что я буду через пять минут", "что скоро приду",
    "что мы начинаем", "что всё готово", "что нужно проверить файл",
    "что ссылка не работает", "привет как дела", "где ты сейчас",
)
TRAIN_MSG_BODIES_EN = (
    "that he is coming", "that i will be late", "that we are starting",
    "that everything is ready", "hi how are you", "where are you now",
)

GREETINGS_RU = (
    "привет", "хай", "здорово", "здарова", "приветик", "добрый день",
    "я говорю привет", "ты меня слышишь", "алло привет",
)
GREETINGS_EN = ("hi", "hello", "hey", "hey there", "good morning", "can you hear me")

PRAISE_RU = (
    "вот это да вот это оно молодец", "да отлично", "супер спасибо",
    "вот так оставляй", "то что надо", "да верно", "ага именно это",
    "отлично то что я хотел", "молодец продолжай", "да это оно",
)
PRAISE_EN = (
    "yes that is it good job", "nice thanks", "perfect keep it here",
    "exactly what i wanted", "yes that one", "great continue",
)

CORRECTIONS_RU = (
    "ой", "ой блядь", "блядь", "еблан", "идиот", "тупорылый идиот",
    "ну ты идиот блядь тупорылый", "нет не туда", "нет не это",
    "нет это не оно", "подожди не то сообщение", "зачем ты закрыл вкладку",
    "где ты открыл вкладку", "а я тебе что просил", "ты опять поставил на стоп",
    "чё ты тупишь блядь", "нет не с самого начала а последнее",
    "не веб версию а приложение", "я не просил это писать",
    "нет у тебя вкладка уже открытая", "ну ты блядь не снизил ты просто выключил",
)
CORRECTIONS_EN = (
    "fuck", "oh fuck", "shit", "idiot", "wrong tab", "no not that one",
    "no wrong message", "not the web version the desktop app", "wait not that tab",
    "why did you pause it again", "why did you close it", "where did you open it",
    "i did not ask for that", "no i meant the last one", "stop do not delete that",
)

NOISE_SHARDS = (
    "ээ", "мм", "угу", "ага", "хм", "о", "а", "ни", "вот", "сто",
    "наза", "мигти", "промту", "порывый", "uh", "um", "hmm", "mm", "er",
)

# Disjoint domains strictly for Head 2 route classification.
DOMAINS_RU: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "youtube": (
        ("открой ютуб", "зайди на youtube", "включи видео на ютубе", "открой плейлист"),
        ("поставь на паузу", "продолжи видео", "открой подписки", "покажи комментарии",
         "громкость на 100", "следующий ролик", "о чём это видео", "листай видео ниже"),
    ),
    "telegram": (
        ("открой телеграм", "зайди в телеграм", "напиши артёму в телеграме"),
        ("напиши ему привет", "удали последнее сообщение", "только у меня удали",
         "прочитай последнее сообщение", "покажи переписку", "отправь ответ"),
    ),
    "reddit": (
        ("открой реддит", "зайди на reddit", "посмотри на reddit посты"),
        ("покажи топ постов", "что они там пишут", "переведи страницу на русский",
         "листай посты ниже", "открой первый пост", "выбери новое вместо горячего"),
    ),
    "browser": (
        ("открой хром", "открой браузер", "открой новую вкладку"),
        ("обнови страницу", "вернись назад", "закрой эту вкладку", "открой историю",
         "переведи страницу", "поищи в закладках", "прокрути ниже"),
    ),
    "coding": (
        ("открой терминал", "зайди на гитхаб", "открой vscode"),
        ("запусти тесты", "прочитай логи", "открой последний коммит", "покажи diff",
         "перейди в ветку main", "проверь ошибку сборки"),
    ),
    "os": (
        ("открой настройки", "открой проводник", "проверь загрузку памяти"),
        ("сделай громкость поменьше", "выключи микрофон", "разверни окно",
         "сверни окно", "переключись на другое окно", "проверь место на диске"),
    ),
}

DOMAINS_EN: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "youtube": (
        ("open youtube", "go to youtube", "play a video on youtube"),
        ("pause the video", "resume playback", "open subscriptions", "show comments"),
    ),
    "telegram": (
        ("open telegram", "launch telegram", "message artem on telegram"),
        ("send him hi", "delete the last message", "only delete it for me", "read it"),
    ),
    "reddit": (
        ("open reddit", "go to reddit", "check reddit posts"),
        ("show the top posts", "what do they say", "translate the page", "open first post"),
    ),
    "browser": (
        ("open chrome", "open browser", "open a new tab"),
        ("refresh the page", "go back", "close this tab", "open history", "scroll down"),
    ),
    "coding": (
        ("open terminal", "go to github", "open vscode"),
        ("run the tests", "read the logs", "check the latest commit", "show the diff"),
    ),
    "os": (
        ("open settings", "open file manager", "check memory usage"),
        ("lower the volume", "mute microphone", "maximize the window", "minimize it"),
    ),
}

OOV_SPLIT_POS = (
    ("Слушай, зайди-ка на Perplexity открой оптимизацию", "", 3),
    ("Открой Obsidian найди заметку про проект", "", 1),
    ("Не понял, чуть-чуть выше сделай, с самого начала начнём", "", 4),
    ("Чё ты тупишь, блядь? Я тебя попросил начало показать", "", 3),
    ("Open Slack check messages from Bob", "", 1),
    ("Launch Notion and open my roadmap", "", 1),
    ("Открой Figma и покажи новый макет", "", 1),
    ("Зайди в Spotify включи альбом", "", 2),
    ("Open Figma export the frame", "please", 1),
    ("Открой Календарь посмотри встречи на завтра", "", 1),
    ("Open Twitch and switch to fullscreen", "", 1),
    ("Открой Калькулятор посчитай сумму", "", 1),
)
OOV_SPLIT_NEG = (
    ("найди бэтмен и робин", ""), ("open batman and robin", ""),
    ("напиши диме что я опаздываю", ""), ("tell sarah that i am coming", ""),
    ("вот это окно справа закрой", ""), ("в этой вкладке открой календарь", ""),
    ("ну блядь открой spotify", ""), ("открой perplexity вкладку которая уже открыта", ""),
    ("найди кофе и чай", ""), ("open design and code", ""),
    ("на почту зайди", ""), ("найди том и джерри", ""),
)
OOV_ROUTES = (
    ("NONE", "", "Хай!", "NEW_GOAL"), ("NONE", "", "Привет!", "NEW_GOAL"),
    ("DONE", "Хай!", "Открой Perplexity", "NEW_GOAL"),
    ("ANSWER", "Хай! -> Привет! Чем могу помочь?", "Открой Perplexity", "NEW_GOAL"),
    ("ANSWER", "Открой Perplexity -> Показал ответ", "Открой Slack и напиши Бобу", "NEW_GOAL"),
    ("DONE", "Открой Perplexity", "Вот это да, вот это оно, молодец.", "CONTINUE_GOAL"),
    ("DONE", "Открой Perplexity", "Видишь, да, что он предлагает, прочитай.", "CONTINUE_GOAL"),
    ("DONE", "Открой Perplexity", "Ой, блядь!", "CORRECT_GOAL"),
    ("DONE", "Открой Linear", "Открой Slack и напиши Бобу", "NEW_GOAL"),
    ("DONE", "Открой Perplexity", "ээ", "NOISE"),
    ("DONE", "Open Obsidian", "Open Spotify and play jazz", "NEW_GOAL"),
    ("DONE", "Open Obsidian", "Fuck, wrong note", "CORRECT_GOAL"),
)
# fmt: on

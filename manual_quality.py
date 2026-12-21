"""Local checks on a single screen. Never infer a speaker from the scene or summary."""
from __future__ import annotations

from dataclasses import dataclass
import re


_LABEL = re.compile(r"^([^:：\n]{1,22})([：:\n])(.+)$", re.DOTALL)
_KANA_NAME = re.compile(r"(?:[A-Za-z]{2,4}\.)?[ァ-ヺ][ァ-ヺー]*(?:・[ァ-ヺ][ァ-ヺー]*)*")
_SHORT_NAME = re.compile(r"[一-龥々]{2,6}")
_ALIAS = re.compile(r"[一-龥々ァ-ヺーA-Za-z]+(?:[·・.][一-龥々ァ-ヺーA-Za-z]+)*")
_CLAUSE = re.compile(r"^[我你他她它谁这那怎为]|[了的在是吗呢吧着过]")
_UI = re.compile(r"菜单|选项|设置|列表|面板|提示框|确认框|道具|技能|按钮|选择界面")
_MENU = re.compile(r"メニュー|スキル|アイテム|ミッション|システム|クエスト|ボタン|設定|選択|操作|ヒント|セーブ|^ロード$")
_CHOICE = re.compile(r"(?m)^[ \t　]*(?:[①-⑳▶▷►◆●■]|(?:[0-9０-９]+|[A-Za-z])[.．、:：)）])")
_ANCHOR = re.compile(r"[。！？!?、，]+[」』”]*\n?|\n")
_PUNCTUATION = str.maketrans("!?、", "！？，")
_PRESERVE_NAMES = re.compile(
    r"(?:仅|只)?(?:游戏(?:中|内)?)?(?:角色名|人物名|姓名|人名)(?:字)?(?:请|一律|默认)?"
    r"(?:保留|保持|沿用)(?:日文|日语)(?:原样|写法|原名)?[。！？.!]*$")


def _speaker(jp, zh, scene, terms, notes, history):
    """Only edit a matching label slot. Dialogue, menu items and names in prose stay intact."""
    src, dst = _LABEL.match(jp), _LABEL.match(zh)
    if not src or not dst or _UI.search(scene or "") or _CHOICE.search(jp):
        return zh, None
    name, sep, body = src.groups()
    alias, delim, translated = dst.groups()
    if (_MENU.search(name) or not _ALIAS.fullmatch(alias)
            or not body.strip() or not translated.strip()):
        return zh, None
    quoted = body.startswith(("「", "『", "“")) and translated.startswith(("「", "『", "“"))
    colon = sep in ":：" and delim in ":："
    if not (quoted or colon or (re.search(r"[ぁ-ゖ]", body) and re.search(r"[。！？!?…」』]", body))):
        return zh, None
    prior = [line.en for line in history[-30:] if line.jp.startswith(name + sep)]
    # A short standalone word may itself be a menu heading. Look for
    # dialogue markers, compound names or prior matching speaker turns.
    if _KANA_NAME.fullmatch(name) and len(name) > 1:
        if not (name in terms or sep in ":：" or quoted or "・" in name or "." in name or prior):
            return zh, None
    elif not (_SHORT_NAME.fullmatch(name)
              and ((quoted and len(alias) == len(name)) or (colon and (prior or name in terms)))):
        return zh, None
    # Free-form instructions may request a localized name. Sub-name glossary
    # rules also need the model to decide how to render the whole.
    # A clearly scoped instruction to retain in-game names agrees with
    # the default. Other free-form preferences remain entirely model-led.
    directives = [s.strip() for s in re.split(r"[，,。；;\n]", notes) if s.strip()]
    keep_name = (directives and _PRESERVE_NAMES.fullmatch(directives[0])
                 and all(s.startswith("现实人物") for s in directives[1:]) and prior)
    if name not in terms and ((notes.strip() and not keep_name)
                              or any(key in name or name in key for key in terms)):
        return zh, None
    preferred = terms.get(name, name)

    # If rows vanished, the first translated line may actually be dialogue.
    # Never overwrite that line based on its length alone.
    if alias not in (name, preferred):
        known_alias = any(line.startswith(alias + delim) for line in prior)
        distinctive = re.search(r"[·・.ァ-ヺ]", alias)
        if not (quoted or colon or known_alias or distinctive):
            if (body.count("\n") != translated.count("\n") or "・" in name
                    or len(alias) > max(4, len(name)) or _CLAUSE.search(alias)):
                return zh, None
    repaired = preferred + sep + translated
    return repaired, name if name not in body else None


def _restore_breaks(jp, zh):
    """Split merged clauses only at unambiguous, corresponding punctuation."""
    if jp.count("\n") <= zh.count("\n") or _CHOICE.search(jp):
        return zh
    # Match punctuation in order. Already present line breaks must agree,
    # including any unpunctuated speaker line.
    src, dst = list(_ANCHOR.finditer(jp)), list(_ANCHOR.finditer(zh))
    if len(src) != len(dst):
        return zh
    insertions = []
    for a, b in zip(src, dst):
        if a.group() == b.group():
            continue
        left, right = (m.group().rstrip("\n").translate(_PUNCTUATION) for m in (a, b))
        if left != right or (b.group().endswith("\n") and not a.group().endswith("\n")):
            return zh
        if a.group().endswith("\n") and not b.group().endswith("\n"):
            if not left or b.end() == len(zh):
                return zh
            insertions.append(b.end())
    for offset in reversed(insertions):
        zh = zh[:offset] + "\n" + zh[offset:]
    return zh


@dataclass(frozen=True)
class Review:
    text: str
    issues: tuple[str, ...]
    line_error: int = 0

    @property
    def penalty(self):
        # Prefer actual content, uncertainty markers and fixed terms over
        # layout. A retry that merely fixes wrapping may lose information.
        return ("empty" in self.issues, "unclear" in self.issues, "term" in self.issues,
                self.line_error, "unsent" in self.issues)


def review(jp, zh, *, scene, terms, notes, history, sent=None):
    """Validate both initial and repair results without recording any dialogue."""
    jp = jp.strip().replace("\r\n", "\n")
    zh = (zh or "").strip().replace("\r\n", "\n")
    if not zh:
        return Review("", ("empty",))
    zh, label = _speaker(jp, zh, scene, terms, notes, history)
    zh = _restore_breaks(jp, zh)
    issues = []
    if jp.count("[判读不明]") > zh.count("[辨认不清]"):
        issues.append("unclear")
    unsent = False
    for key, value in terms.items():
        if any(key != longer and key in longer for longer in terms):
            continue
        if value not in zh:
            issues.append("term")
            break
        if sent is not None and sent.get(key) != value and key != label:
            unsent = True
    else:
        if unsent:
            issues.append("unsent")
    line_error = abs(zh.count("\n") - jp.count("\n"))
    line_error += sum(bool(a.strip()) != bool(b.strip()) for a, b in zip(jp.split("\n"), zh.split("\n")))
    if line_error:
        issues.append("lines")
    return Review(zh, tuple(issues), line_error)

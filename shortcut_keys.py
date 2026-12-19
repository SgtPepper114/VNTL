"""Portable labels for global shortcuts, including headless config readers."""

DEFAULT_SCREEN = "Ctrl+Alt+T"
DEFAULT_VOICE = "Ctrl+Alt+Y"
TOGGLE_VISIBLE = "Ctrl+Alt+H"

# Windows VK_F1 through VK_F11. F12 is reserved for the debugger.
_MODS = {"Ctrl": 0x0002, "Alt": 0x0001, "Shift": 0x0004}
_KEYS = {c: ord(c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"}
_KEYS.update({f"F{i}": 0x6F + i for i in range(1, 12)})


def normalize_shortcut(value: object) -> str:
    """Allow a single chord, never an unmodified typing key."""
    if not isinstance(value, str) or len(value) > 40 or not value.isascii():
        return ""
    *prefix, key = [part.strip().upper() for part in value.split("+")]
    mods = {part.title() for part in prefix}
    if key not in _KEYS or len(mods) != len(prefix) or not mods <= _MODS.keys():
        return ""
    if len(key) == 1 and not mods.intersection(("Ctrl", "Alt")):
        return ""
    return "+".join([mod for mod in _MODS if mod in mods] + [key])


def shortcut_pair(screen, voice):
    """Restore usable defaults for old or malformed preferences."""
    screen = normalize_shortcut(screen)
    voice = normalize_shortcut(voice)
    if not screen or screen == TOGGLE_VISIBLE:
        screen = DEFAULT_SCREEN
    if not voice or voice in (TOGGLE_VISIBLE, screen):
        voice = DEFAULT_VOICE if screen != DEFAULT_VOICE else DEFAULT_SCREEN
    return screen, voice


def native_keys(label: str) -> tuple[int, int]:
    *mods, key = label.split("+")
    return sum(_MODS[mod] for mod in mods), _KEYS[key]

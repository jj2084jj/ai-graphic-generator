from typing import Optional


def build_full_prompt(
    user_prompt: str,
    prefix: Optional[str] = None,
    suffix: Optional[str] = None,
) -> str:
    """Build the full prompt by combining style prefix + user prompt + style suffix.

    This is the core of the TOSST-style prompt template system.
    Each style has a prefix and suffix that wrap the user's prompt
    to maintain consistent style across generations.
    """
    parts = []

    if prefix and prefix.strip():
        parts.append(prefix.strip())

    parts.append(user_prompt.strip())

    if suffix and suffix.strip():
        parts.append(suffix.strip())

    return " ".join(parts)


# Default style templates for quick use
DEFAULT_STYLES = {
    "toss-brand": {
        "prefix": "In the style of TOK,",
        "suffix": ", clean vector illustration, flat colors, minimal design, white background",
    },
    "3d-render": {
        "prefix": "3D rendered",
        "suffix": ", isometric view, soft lighting, pastel colors, high quality render",
    },
    "watercolor": {
        "prefix": "Watercolor painting of",
        "suffix": ", soft edges, flowing colors, artistic, paper texture",
    },
    "pixel-art": {
        "prefix": "Pixel art of",
        "suffix": ", 16-bit style, retro gaming aesthetic, clean pixels",
    },
}

"""
Prompt templates for the three LLM-driven prior-generation tasks described in
Section III-C of the paper:
  1. Multistage aspect-level sentiment CoT reasoning on the text side.
  2. Progressive sentiment caption reasoning on the visual side.
  3. Dynamic, context-aware emoji attribute parsing.

These are re-created to match the paper's described three-stage structure (initial
polarity prediction -> trigger-word localization -> implicit sentiment inference for
text; core-entity identification -> affective-implication projection for images), since
the paper shows the templates as embedded figures rather than plain text.
"""

TEXT_COT_TEMPLATE = """You are an expert aspect-based sentiment analyst reviewing tourism \
and social-media posts. Analyze the review below with respect to the given aspect, using \
three explicit reasoning stages.

Review: "{review_text}"
Aspect: "{aspect_term}"

Follow these stages, writing out your reasoning for each:
Stage 1 - Initial polarity prediction: Give a first-pass guess (positive / neutral / \
negative) for how the reviewer feels about the aspect, based on the literal wording.
Stage 2 - Trigger word localization: Identify the specific words, phrases, or emojis in \
the review that most strongly signal emotion toward this aspect (e.g. intensifiers, \
negations, sarcasm markers, contradictory tone).
Stage 3 - Implicit sentiment inference: Reconsider Stage 1 in light of Stage 2. Explicitly \
check for sarcasm, verbal irony, or contradiction between literal words and true intent. \
State your final reasoning chain and revised understanding of the sentiment toward the \
aspect.

Respond with your full reasoning text only (do not output a final label here)."""


IMAGE_CAPTION_TEMPLATE = """You are an expert visual sentiment analyst supporting a \
tourism review classification system. Look at the image and perform two steps.

Step 1 - Core entity identification: List the main visual entities, scene elements, and \
notable conditions in the image (e.g. crowding, lighting, cleanliness, facial expressions, \
image quality/focus).
Step 2 - Affective implication projection: For each identified entity/condition, describe \
what emotional or evaluative implication it plausibly carries in a tourism-review context \
(e.g. a long queue implies frustration, a blurry dim photo implies a poor capture moment \
or poor experience, a bright clean space implies satisfaction).

Write a coherent caption-style paragraph combining both steps. This caption will be used \
as auxiliary sentiment-conditioning context, not as a literal image description."""


EMOJI_PARSER_TEMPLATE = """You are a context-aware emoji semantics parser for social-media \
and tourism reviews. Emoji meaning is highly context-dependent (e.g. a smiley can be \
genuine warmth or bitter sarcasm depending on surrounding text).

Full review context: "{review_text}"
Emoji symbols to parse (in order of appearance): {emoji_list}

For EACH emoji, output a JSON object with exactly these fields:
  "emoji": the emoji character
  "description": a short free-text description of what this emoji is actually conveying \
IN THIS CONTEXT (not its literal/dictionary meaning)
  "intensity": a float in [0, 1] for how strongly it conveys that emotion
  "polarity": one of "positive", "neutral", "negative" reflecting its contextual polarity \
(NOT its default appearance-based polarity)

Return a JSON array of these objects, one per emoji, in the same order as given. Output \
ONLY the JSON array, no extra commentary."""


def build_text_cot_prompt(review_text: str, aspect_term: str) -> str:
    return TEXT_COT_TEMPLATE.format(review_text=review_text, aspect_term=aspect_term)


def build_image_caption_prompt() -> str:
    # Multimodal LLM call: image is passed separately as an image input alongside this prompt.
    return IMAGE_CAPTION_TEMPLATE


def build_emoji_parser_prompt(review_text: str, emojis) -> str:
    emoji_list_str = " ".join(emojis)
    return EMOJI_PARSER_TEMPLATE.format(review_text=review_text, emoji_list=emoji_list_str)

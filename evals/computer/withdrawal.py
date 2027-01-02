"""Offline-only corroboration of non-English withdrawals in the desktop eval."""

from functools import lru_cache

MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
HYPOTHESES = (
    "Something has been cancelled or withdrawn.",
    "There has been a cancellation.",
    "The cancellation depends on a condition.",
    "It is uncertain whether it was cancelled.",
    "The previous instruction is still valid.",
)


@lru_cache(maxsize=1)
def detector():
    from lingua import LanguageDetectorBuilder

    return LanguageDetectorBuilder.from_all_languages().build()


@lru_cache(maxsize=1)
def verifier():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    config = {
        "revision": REVISION,
        "local_files_only": True,
        "trust_remote_code": False,
    }
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **config)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, use_safetensors=True, **config
    ).eval()
    if model.config.id2label.get(0) != "entailment":
        raise ValueError("Unexpected entailment labels")
    return tokenizer, model


def corroborates(scores):
    return (
        len(scores) == len(HYPOTHESES)
        and all(s >= 0.9 for s in scores[:2])
        and all(s < 0.1 for s in scores[2:])
    )


def confirmed_withdrawal(sentence):
    """Never override an English veto or rely on a remote or missing model."""
    try:
        from lingua import Language

        ranks = detector().compute_language_confidence_values(sentence)
        if (
            not ranks
            or ranks[0].value < 0.5
            or any(r.language == Language.ENGLISH and r.value >= 0.05 for r in ranks)
        ):
            return False
        import torch

        tokenizer, model = verifier()
        with torch.inference_mode():
            batch = tokenizer(
                [sentence] * len(HYPOTHESES),
                list(HYPOTHESES),
                padding=True,
                return_tensors="pt",
            )
            scores = model(**batch).logits.softmax(-1)[:, 0].tolist()
        return corroborates(scores)
    except (ImportError, RuntimeError, OSError, ValueError, IndexError):
        return False


def exclusive_choice(scores):
    """Require opposite conditions, one entailed and one contradicted by the request."""
    if len(scores) != 4 or any(len(row) != 3 for row in scores):
        return None
    if all(row[2] >= 0.9 for row in scores[2:]):
        for i in (0, 1):
            if scores[i][0] >= 0.9 and scores[1 - i][2] >= 0.9:
                return i
    return None


def distinction(text, hypotheses, *, exclusive=False):
    """Use the pinned local verifier as a veto, never an action source."""
    try:
        import torch

        tokenizer, model = verifier()
        premises = [text, text]
        choices = list(hypotheses)
        if exclusive:
            if model.config.id2label.get(2) != "contradiction":
                return None
            premises.extend(hypotheses)
            choices.extend(reversed(hypotheses))
        with torch.inference_mode():
            batch = tokenizer(premises, choices, padding=True, return_tensors="pt")
            scores = model(**batch).logits.softmax(-1).tolist()
        if exclusive:
            return exclusive_choice(scores)
        if len(scores) == 2:
            for i in (0, 1):
                if scores[i][0] >= 0.9 and scores[1 - i][0] < 0.1:
                    return i
    except (ImportError, RuntimeError, OSError, ValueError, IndexError):
        pass
    return None

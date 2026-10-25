"""The four claim kinds and the rules that classify them.

Classification is deliberately **rule-based**, with the LLM's guess treated as
a hint rather than as truth. A sentence that names a hyperparameter and a
number is a ``parameter`` claim no matter what the model said, because that
is the kind a reviewer can most usefully check against a config file.
"""

from __future__ import annotations

import re

from paperaudit.models import ClaimKind

# --------------------------------------------------------------------------------------
# Motive / summary language — statements that cannot be refuted by code.
# --------------------------------------------------------------------------------------

MOTIVATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bwe (propose|introduce|present|develop)\b", re.I),
    re.compile(r"\bnovel\b", re.I),
    re.compile(r"\b(state[- ]of[- ]the[- ]art|sota|state[- ]of[- ]art)\b", re.I),
    re.compile(r"\b(significant|significantly|substantial|substantially)\b", re.I),
    re.compile(r"\b(effective|effectively|efficient|efficiently|robust|robustly)\b", re.I),
    re.compile(r"\b(compelling|convincing|remarkable|impressive|excellent)\b", re.I),
    re.compile(r"\b(outperform(?:s|ed|ing)?|superior to|surpass(?:es|ed)?)\b", re.I),
    re.compile(
        r"\b(demonstrat(?:e|es|ed) (?:the )?(?:effectiveness|benefit|advantage|superiority))\b",
        re.I,
    ),
    re.compile(r"\b(lightweight|simple|elegant|natural|intuitive)\b", re.I),
    re.compile(
        r"\b(extensive|comprehensive|thorough) (experiments?|evaluations?|results?)\b", re.I
    ),
    re.compile(r"\b(demonstrat(?:e|es|ed)|confirm(?:s|ed)?|validat(?:e|es|ed))\b", re.I),
    re.compile(r"\b(proves?|proved)\b", re.I),
    re.compile(r"\b(we (believe|argue|conjecture)|it is (clear|evident|obvious))\b", re.I),
    re.compile(r"\b(achiev(?:e|es|ed)|attain(?:s|ed)?) (?:state[- ]of[- ]the[- ]art|new)\b", re.I),
    re.compile(r"\b(significant improvement|consistent improvement)\b", re.I),
)

# Chinese equivalents — the tool supports bilingual papers.
MOTIVATION_PATTERNS_CN: tuple[re.Pattern[str], ...] = (
    re.compile(r"我们(提出|引入|设计|设计了|构建)"),
    re.compile(r"( novel |全新|首创|首次提出)"),
    re.compile(r"(显著|明显|大幅度)(地)?(提升|改善|优于|提高)"),
    re.compile(r"(效果|性能)(良好|优秀|出色|优异)"),
    re.compile(r"(充分|大量|广泛)的实验(表明|证明了)"),
    re.compile(r"(取得了|达到了)(最优|最好|领先)"),
    re.compile(r"(验证了|证明了)"),
)

# --------------------------------------------------------------------------------------
# Kind heuristics
# --------------------------------------------------------------------------------------

PARAMETER_HINTS: tuple[str, ...] = (
    "batch size",
    "learning rate",
    "epochs",
    "iterations",
    "steps",
    "weight decay",
    "momentum",
    "dropout",
    "hidden size",
    "embedding dim",
    "num heads",
    "num layers",
    "num layers",
    "temperature",
    "threshold",
    "warmup",
    "scheduler",
    "optimizer",
    "weight",
    "regularization",
    "lambda",
    "beta",
    "alpha",
    "seed",
    "patience",
    "分辨率",
    "学习率",
    "批大小",
    "迭代",
    "权重",
    "正则",
    "阈值",
    "轮数",
    "种子",
)

DATAFLOW_HINTS: tuple[str, ...] = (
    "preprocess",
    "pre-processing",
    "normalize",
    "normalise",
    "standardize",
    "augment",
    "resize",
    "crop",
    "shuffle",
    "tokenize",
    "masking",
    "padding",
    "dataloader",
    "data loader",
    "data_loader",
    "transform",
    "sampling",
    "image preprocessing",
    "train_test_split",
    "split the dataset",
    "dataset is split",
    "data split",
    "预处理",
    "归一化",
    "标准化",
    "增强",
    "数据集",
    "采样",
    "变换",
)

EXPERIMENT_HINTS: tuple[str, ...] = (
    "we train",
    "we evaluate",
    "we report",
    "we compare",
    "we use the",
    "baseline",
    "metric",
    "accuracy",
    "f1",
    "bleu",
    "rouge",
    "mAP",
    "benchmark",
    "ablation",
    "cross-validation",
    "split",
    "epoch",
    "schedule",
    "convergence",
    "hyperparameter",
    "训练",
    "评估",
    "评测",
    "基线",
    "指标",
    "准确率",
    "对比实验",
    "消融",
)

EQUATION_HINTS: tuple[str, ...] = (
    "loss",
    "objective",
    "regulariz",
    "update rule",
    "gradient",
    "denote",
    "defined as",
    "we define",
    "equation",
    "objective function",
    "energy",
    "divergence",
    "损失",
    "目标函数",
    "正则",
    "梯度",
    "定义为",
    "更新",
)

_NUMBER_RE = re.compile(r"\d")
_VALUE_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(%|percent|ms|s|sec|seconds?|minutes?|hours?|"
    r"gb|mb|kb|mib|gbib|px|pixels?|×|x)?",
    re.I,
)
_SET_TO_RE = re.compile(
    r"\b(set(?:s|ting)?|configure[sd]?|configur(?:e|ed|ation)|use[sd]?|using|with|of|"
    r"equal(?:s|ling)?\s+to|is|are|to)\b",
    re.I,
)


def is_motivational(text: str) -> bool:
    """True when a sentence is motivation/summary rather than a checkable claim."""
    if _NUMBER_RE.search(text) and _SET_TO_RE.search(text):
        # A concrete statement wins over a motivational keyword.
        return False
    return any(pattern.search(text) for pattern in MOTIVATION_PATTERNS + MOTIVATION_PATTERNS_CN)


def classify_kind(
    text: str,
    *,
    llm_hint: ClaimKind | None = None,
    search_keys: list[str] | None = None,
) -> ClaimKind:
    """Classify a claim, overriding the model's hint when the text is clear.

    The rules are applied in order of how strong the signal is:

    1. An explicit formula/objective marker -> ``equation``.
    2. A named hyperparameter plus a value -> ``parameter``.
    3. Otherwise the hint categories are **counted**, and the one with the
       most matching markers wins. Counting rather than first-match avoids
       the trap where the word "split" in "validation split" would pull an
       experimental claim into the dataflow category.
    4. If nothing matched, the model's hint is used, then ``experiment``.
    """
    lowered = text.lower()
    keys = " ".join(search_keys or []).lower()

    def has(hints: tuple[str, ...]) -> bool:
        return any(h in lowered for h in hints)

    def count(hints: tuple[str, ...]) -> int:
        return sum(1 for h in hints if h in lowered)

    if has(EQUATION_HINTS) and ("=" in text or "∑" in text or "$\\" in text):
        return ClaimKind.EQUATION

    if has(PARAMETER_HINTS) and _NUMBER_RE.search(text):
        return ClaimKind.PARAMETER
    if any(h in keys for h in PARAMETER_HINTS) and _NUMBER_RE.search(text):
        return ClaimKind.PARAMETER

    scores = {
        ClaimKind.DATAFLOW: count(DATAFLOW_HINTS),
        ClaimKind.EXPERIMENT: count(EXPERIMENT_HINTS),
    }
    best = max(scores.items(), key=lambda item: item[1])
    if best[1] > 0:
        return best[0]

    if llm_hint is not None:
        return llm_hint

    return ClaimKind.EXPERIMENT


def kind_label(kind: ClaimKind) -> tuple[str, str]:
    """(Chinese label, English label) for a claim kind."""
    return {
        ClaimKind.EQUATION: ("公式", "Equation"),
        ClaimKind.PARAMETER: ("超参设置", "Parameter"),
        ClaimKind.DATAFLOW: ("数据处理", "Dataflow"),
        ClaimKind.EXPERIMENT: ("实验设置", "Experiment"),
    }[kind]


def infer_search_keys(text: str, limit: int = 6) -> list[str]:
    """Derive retrieval keys from a claim when the model did not supply any.

    Uses identifier-shaped tokens (snake_case, camelCase, dotted keys) plus
    numeric literals, because those are what a code search can match on.
    """
    keys: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        value = value.strip().strip(".,;:()[]")
        if not value or len(value) < 2:
            return
        key = value.lower()
        if key in seen:
            return
        seen.add(key)
        keys.append(value)

    for match in re.finditer(r"\b[A-Za-z_][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b", text):
        add(match.group(0))
    for match in re.finditer(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b", text):
        add(match.group(0))
    for match in re.finditer(r"\b\d+(?:\.\d+)?\b", text):
        add(match.group(0))
    for hint in PARAMETER_HINTS:
        if hint in text.lower():
            add(hint)

    return keys[:limit]

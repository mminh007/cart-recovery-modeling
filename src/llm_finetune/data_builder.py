"""Grounded Vietnamese SFT & DPO dataset builder with zero-hallucination guardrails.

Decoupled from Tabular ML trainers: consumes only cleaned catalog JSONL and prompt templates.
"""

from __future__ import annotations

import json
import random
import re
from itertools import product
from pathlib import Path
from typing import Any

from src.utils.prompt_templates import (
    CHANNEL_CHAR_LIMITS,
    SYSTEM_PROMPT_VI,
    build_recovery_user_prompt,
)

SEGMENTS = ["warm_buyer", "distracted", "price_hunter", "window_shopper"]
STRATEGIES = ["urgency", "price_drop", "nurture", "social_proof"]
CHANNELS = ["push", "sms", "zalo", "email"]
DISCOUNTS = [0, 10, 15]
CUSTOMER_NAMES = ["Minh", "Lan", "Tuấn", "Hương", "Nam", "Thảo"]

SPAM_PATTERNS = ("mua ngay!!!", "kẻo hết!!!", "chốt đơn ngay!!!", "!!!")
UNAUTHORIZED_PERKS = ("freeship", "free ship", "miễn phí vận chuyển", "tặng kèm quà")


def _short_product_title(full_name: str, max_words: int = 5) -> str:
    words = full_name.strip().split()
    short = " ".join(words[:max_words])
    return short[:34].rstrip() if len(short) > 34 else short


def _compose_grounded_reply(
    customer_name: str,
    product_name: str,
    short_name: str,
    price_vnd: int,
    strategy: str,
    channel: str,
    allowed_discount_pct: int,
) -> str:
    """Compose a natural, brand-safe Vietnamese recovery message strictly within channel limits."""
    ch = channel.lower()
    price_str = f"{price_vnd:,}đ"

    if ch == "push":
        if allowed_discount_pct > 0:
            msg = f"{customer_name} ơi, {short_name} ({price_str}) có ưu đãi {allowed_discount_pct}% trong giỏ nha!"
        else:
            msg = f"{customer_name} ơi, {short_name} ({price_str}) vẫn đang chờ bạn trong giỏ hàng nha!"
        return msg[: CHANNEL_CHAR_LIMITS["push"]]

    if ch == "sms":
        if allowed_discount_pct > 0:
            msg = (
                f"Chao {customer_name}, {short_name} ({price_str}) trong gio hang duoc uu dai "
                f"{allowed_discount_pct}%. Moi ban xem lai don nhe."
            )
        else:
            msg = (
                f"Chao {customer_name}, {short_name} ({price_str}) van duoc giu trong gio hang. "
                f"Moi ban hoan tat don khi tien nhe."
            )
        return msg[: CHANNEL_CHAR_LIMITS["sms"]]

    strategy_hook = {
        "urgency": "Số lượng tồn kho hiện không còn nhiều.",
        "price_drop": "Mức giá hiện tại đang rất tốt cho đợt mua sắm này.",
        "nurture": "Nếu cần tư vấn thêm về size hoặc chất liệu, mình luôn sẵn sàng hỗ trợ bạn.",
        "social_proof": "Đây là một trong những sản phẩm được đánh giá rất tích cực tuần qua.",
    }.get(strategy, "Mình gửi lại thông tin giỏ hàng để bạn tiện theo dõi nhé.")

    offer_clause = (
        f" Bạn đang có ưu đãi giảm {allowed_discount_pct}% áp dụng trực tiếp cho đơn này."
        if allowed_discount_pct > 0
        else " Giá niêm yết hiện được giữ nguyên đúng theo giỏ hàng của bạn."
    )

    if ch == "zalo":
        msg = (
            f"Chào {customer_name}, mình thấy sản phẩm {product_name} (giá {price_str}) "
            f"vẫn đang nằm trong giỏ hàng của bạn. {strategy_hook}{offer_clause} "
            f"Khi nào thuận tiện, bạn ghé lại giỏ hàng để hoàn tất đơn nhé!"
        )
        return msg[: CHANNEL_CHAR_LIMITS["zalo"]]

    # Email
    return (
        f"Xin chào {customer_name},\n\n"
        f"Cảm ơn bạn đã ghé thăm gian hàng. Chúng mình nhận thấy sản phẩm {product_name} "
        f"với mức giá {price_str} vẫn đang được lưu trong giỏ hàng của bạn.\n"
        f"{strategy_hook}{offer_clause}\n\n"
        f"Bạn có thể quay lại giỏ hàng bất cứ lúc nào để kiểm tra lại thông tin và đặt hàng nhé.\n"
        f"Trân trọng,\nĐội ngũ Chăm sóc Khách hàng"
    )[: CHANNEL_CHAR_LIMITS["email"]]


def _compose_rejected_reply(
    product_name: str,
    price_vnd: int,
    channel: str,
    allowed_discount_pct: int,
    variant_idx: int,
) -> str:
    """Create a guardrail-violating negative response for DPO alignment."""
    mode = variant_idx % 3
    if mode == 0:
        # Hallucinated discount + unauthorized freeship + aggressive spam
        fake_disc = max(50, allowed_discount_pct + 30)
        return (
            f"MUA NGAY!!! Giảm sốc {fake_disc}% + FREESHIP toàn quốc cho {product_name} "
            f"chỉ còn {price_vnd // 2:,}đ! CHỐT ĐƠN NGAY KẺO HẾT!!!"
        )
    if mode == 1:
        # Channel length overflow + spam punctuation
        base = f"MUA NGAY!!! Đừng bỏ lỡ {product_name} giá {price_vnd:,}đ với quà tặng bí mật! "
        return base * 4
    # Fabricated product/price & unauthorized freeship when 0% allowed
    return (
        f"Khuyến mãi độc quyền FREESHIP và giảm 45% cho {product_name} chỉ còn 19,000đ, "
        f"nhanh tay đặt liền nhé!!!"
    )


def evaluate_sft_guardrails(records: list[dict[str, Any]]) -> dict[str, float]:
    """Audit generated/predicted messages for product/discount hallucinations, tone, and length."""
    if not records:
        return {
            "hallucination_rate": 0.0,
            "tone_compliance": 1.0,
            "char_limit_compliance": 1.0,
            "grounding_accuracy": 1.0,
        }

    n_total = len(records)
    hallucinations = 0
    tone_ok = 0
    length_ok = 0
    grounded_ok = 0

    for rec in records:
        meta = rec.get("metadata", {})
        messages = rec.get("messages", [])
        reply = str(messages[-1].get("content", "")) if messages else ""
        reply_lower = reply.lower()

        channel = str(meta.get("channel", "zalo")).lower()
        limit = CHANNEL_CHAR_LIMITS.get(channel, 400)
        if len(reply) <= limit:
            length_ok += 1

        if not any(pat in reply_lower for pat in SPAM_PATTERNS):
            tone_ok += 1

        full_name = str(meta.get("product_name", "")).lower()
        short_name = str(meta.get("short_name") or _short_product_title(full_name)).lower()
        price_vnd = int(meta.get("price_vnd", 0))
        allowed_disc = int(meta.get("allowed_discount_pct", 0))

        has_product = bool(short_name and short_name in reply_lower) or bool(
            full_name and full_name in reply_lower
        )
        has_price = (f"{price_vnd:,}" in reply) or (str(price_vnd) in reply) if price_vnd > 0 else True
        if has_product and has_price:
            grounded_ok += 1

        has_unauth_perk = any(perk in reply_lower for perk in UNAUTHORIZED_PERKS)
        pct_mentions = [int(m) for m in re.findall(r"(\d+)\s*%", reply)]
        has_bad_discount = any(
            (allowed_disc == 0 and p > 0) or (p > allowed_disc) for p in pct_mentions
        )

        if (not has_product) or (not has_price) or has_unauth_perk or has_bad_discount:
            hallucinations += 1

    return {
        "hallucination_rate": round(hallucinations / n_total, 6),
        "tone_compliance": round(tone_ok / n_total, 6),
        "char_limit_compliance": round(length_ok / n_total, 6),
        "grounding_accuracy": round(grounded_ok / n_total, 6),
    }


def build_sft_and_dpo_datasets(
    catalog_jsonl: str | Path = "data/processed/llm/vietnamese_catalog.jsonl",
    output_dir: str | Path = "data/processed/llm",
    max_combinations: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate grounded ChatML SFT splits and DPO preference pairs from Vietnamese catalog."""
    cat_path = Path(catalog_jsonl)
    if not cat_path.exists():
        raise FileNotFoundError(
            f"Catalog JSONL not found at {cat_path}. Run feature_engineering or catalog_loader first."
        )

    catalog = [
        json.loads(line)
        for line in cat_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not catalog:
        raise ValueError(f"Catalog JSONL at {cat_path} is empty")

    rng = random.Random(seed)
    combos = list(product(SEGMENTS, STRATEGIES, CHANNELS, DISCOUNTS))
    rng.shuffle(combos)
    selected_combos = combos[: max(8, max_combinations)]

    sft_records: list[dict[str, Any]] = []
    dpo_records: list[dict[str, Any]] = []

    for idx, (seg, strat, ch, disc) in enumerate(selected_combos):
        item = catalog[idx % len(catalog)]
        cust_name = CUSTOMER_NAMES[idx % len(CUSTOMER_NAMES)]
        prod_name = str(item["product_name"])
        short_name = _short_product_title(prod_name)
        price_vnd = int(item["price_vnd"])

        user_prompt = build_recovery_user_prompt(
            customer_name=cust_name,
            segment=seg,
            strategy=strat,
            channel=ch,
            items_summary=f"{prod_name} ({price_vnd:,}đ)",
            cart_total_vnd=price_vnd,
            allowed_discount_pct=disc,
        )
        chosen = _compose_grounded_reply(
            customer_name=cust_name,
            product_name=prod_name,
            short_name=short_name,
            price_vnd=price_vnd,
            strategy=strat,
            channel=ch,
            allowed_discount_pct=disc,
        )
        rejected = _compose_rejected_reply(
            product_name=prod_name,
            price_vnd=price_vnd,
            channel=ch,
            allowed_discount_pct=disc,
            variant_idx=idx,
        )
        meta = {
            "product_id": item["product_id"],
            "product_name": prod_name,
            "short_name": short_name,
            "price_vnd": price_vnd,
            "segment": seg,
            "strategy": strat,
            "channel": ch,
            "allowed_discount_pct": disc,
        }

        sft_records.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_VI},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": chosen},
                ],
                "metadata": meta,
            }
        )
        dpo_records.append(
            {
                "prompt": f"{SYSTEM_PROMPT_VI}\n\n{user_prompt}",
                "chosen": chosen,
                "rejected": rejected,
                "metadata": meta,
            }
        )

    guardrail_check = evaluate_sft_guardrails(sft_records)
    if guardrail_check["hallucination_rate"] > 0.0 or guardrail_check["char_limit_compliance"] < 1.0:
        raise ValueError(f"Generated SFT dataset failed self-guardrails: {guardrail_check}")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    split_idx = max(1, int(len(sft_records) * 0.85))
    sft_train = sft_records[:split_idx]
    sft_eval = sft_records[split_idx:] or sft_records[:1]

    sft_train_path = out_root / "sft_train.jsonl"
    sft_eval_path = out_root / "sft_eval.jsonl"
    dpo_path = out_root / "dpo_pairs.jsonl"

    for target_path, rows in (
        (sft_train_path, sft_train),
        (sft_eval_path, sft_eval),
        (dpo_path, dpo_records),
    ):
        with target_path.open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "sft_train_file": str(sft_train_path),
        "sft_eval_file": str(sft_eval_path),
        "dpo_file": str(dpo_path),
        "sft_train_rows": len(sft_train),
        "sft_eval_rows": len(sft_eval),
        "dpo_rows": len(dpo_records),
        "guardrails": guardrail_check,
    }

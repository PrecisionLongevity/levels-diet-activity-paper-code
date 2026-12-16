"""Ordered 38-rule food-group classifier mapping free-text meal items to 29 groups and 3 broad categories.

Reads `source_data/food_group_rules.csv` (Supplementary Table S1). Each logged food item
is matched against the 38 regular-expression rules in priority order; the first matching
include regex whose exclude regex does not match assigns the item's food group.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import pandas as pd

from .paths import source_data_path

WHOLE_PLANT = [
    "vegetables",
    "fruit",
    "legumes",
    "nuts & seeds",
    "whole grains",
    "avocado & olives",
    "soy foods",
    "starchy vegetables",
]

ANIMAL = [
    "red meat",
    "processed meat",
    "poultry",
    "eggs",
    "fish & seafood",
    "cheese",
    "cream & butter",
    "milk & yogurt",
]

REFINED = [
    "refined grains",
    "sweets & added sugars",
    "sugary drinks",
    "fruit juice",
    "savory snacks",
    "potatoes",
    "mixed dishes",
]

OTHER = [
    "added fats & oils",
    "alcohol",
    "coffee, tea & unsweetened drinks",
    "condiments, sauces & seasonings",
    "plant milks",
    "protein supplements",
]

UNCLASSIFIED = "other / unclassified"

CATEGORY_MAP: dict[str, str] = {
    **{g: "Whole plant" for g in WHOLE_PLANT},
    **{g: "Animal" for g in ANIMAL},
    **{g: "Refined or processed" for g in REFINED},
    **{g: "Other" for g in OTHER},
    UNCLASSIFIED: "Unclassified",
}


@dataclass(frozen=True)
class FoodRule:
    order: int
    rule_id: str
    food_group: str
    include_re: re.Pattern[str]
    exclude_re: re.Pattern[str] | None


class FoodClassifier:
    """Apply the study's 38 ordered regex food-classification rules to free-text food items."""

    def __init__(self, rules_csv: str | Path | None = None) -> None:
        path = Path(rules_csv) if rules_csv is not None else source_data_path("food_group_rules.csv")
        df = pd.read_csv(path).sort_values("order")
        self.rules: list[FoodRule] = [
            FoodRule(
                order=int(row.order),
                rule_id=str(row.rule_id),
                food_group=str(row.food_group),
                include_re=re.compile(str(row.include_regex), re.IGNORECASE),
                exclude_re=(
                    re.compile(str(row.exclude_regex), re.IGNORECASE)
                    if isinstance(row.exclude_regex, str) and row.exclude_regex.strip()
                    else None
                ),
            )
            for row in df.itertuples(index=False)
        ]

    def classify(self, text: str) -> str:
        """Return the food group for a single free-text food item name."""
        s = str(text or "").strip().lower()
        if not s:
            return UNCLASSIFIED
        for rule in self.rules:
            if rule.include_re.search(s) and not (rule.exclude_re and rule.exclude_re.search(s)):
                return rule.food_group
        return UNCLASSIFIED

    def category(self, food_group: str) -> str:
        """Map a food group name to its broad category (Whole plant, Animal, Refined or processed, Other, Unclassified)."""
        return CATEGORY_MAP.get(food_group, "Unclassified")

    def classify_items(self, items: pd.Series) -> pd.DataFrame:
        """Classify a Series of food item names, returning `food_group` and `category` columns."""
        unique_vals = pd.Series(items.fillna("").astype(str).str.strip().str.lower().unique())
        mapping = {txt: self.classify(txt) for txt in unique_vals}
        groups = items.fillna("").astype(str).str.strip().str.lower().map(mapping)
        return pd.DataFrame({"food_group": groups, "category": groups.map(self.category)}, index=items.index)

    def compute_energy_shares(
        self,
        logs: pd.DataFrame,
        *,
        user_col: str = "user_id",
        item_col: str = "food_item",
        kcal_col: str = "calories",
    ) -> pd.DataFrame:
        """Aggregate item-level food logs into per-person energy shares (in % and 5%-energy units).

        Returns a DataFrame indexed by `user_col` with columns:
          wp_pct, an_pct, rf_pct, ot_pct, un_pct (percent of total logged energy, summing to 100%)
          wp5, an5, rf5, ot5, un5                (units of 5% of total logged energy, for substitution models)
        """
        classified = self.classify_items(logs[item_col])
        df = logs[[user_col, kcal_col]].copy()
        df["category"] = classified["category"]
        cat_kcal = df.groupby([user_col, "category"])[kcal_col].sum().unstack(fill_value=0.0)
        for col in ("Whole plant", "Animal", "Refined or processed", "Other", "Unclassified"):
            if col not in cat_kcal.columns:
                cat_kcal[col] = 0.0
        total = cat_kcal.sum(axis=1).replace(0.0, float("nan"))
        pct = cat_kcal.div(total, axis=0) * 100.0
        out = pd.DataFrame(
            {
                "wp_pct": pct["Whole plant"],
                "an_pct": pct["Animal"],
                "rf_pct": pct["Refined or processed"],
                "ot_pct": pct["Other"],
                "un_pct": pct["Unclassified"],
            },
            index=pct.index,
        )
        for prefix in ("wp", "an", "rf", "ot", "un"):
            out[f"{prefix}5"] = out[f"{prefix}_pct"] / 5.0
        return out

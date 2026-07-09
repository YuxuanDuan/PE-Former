from dataclasses import dataclass
from enum import Enum


class AttentionSelector(str, Enum):
    ATT = "ATT"
    ATT_PS = "ATT_PS"
    NATT = "NATT"
    NATT_PS = "NATT_PS"


class FFNSelector(str, Enum):
    FFN = "FFN"
    FFN_PS = "FFN_PS"


class DiagonalSelector(str, Enum):
    ON = "ON"
    OFF = "OFF"


@dataclass(frozen=True)
class ModuleRecipe:
    attention_selector: AttentionSelector
    ffn_selector: FFNSelector
    diagonal_selector: DiagonalSelector


TASK_TO_MODULE_RECIPE = {
    "CB": ModuleRecipe(AttentionSelector.NATT_PS, FFNSelector.FFN_PS, DiagonalSelector.ON),
    "MISO": ModuleRecipe(AttentionSelector.ATT_PS, FFNSelector.FFN_PS, DiagonalSelector.OFF),
    "MIMO": ModuleRecipe(AttentionSelector.NATT_PS, FFNSelector.FFN_PS, DiagonalSelector.OFF),
    "WBMISO": ModuleRecipe(AttentionSelector.ATT_PS, FFNSelector.FFN_PS, DiagonalSelector.OFF),
    "MCPA": ModuleRecipe(AttentionSelector.ATT_PS, FFNSelector.FFN_PS, DiagonalSelector.ON),
    "D2DPC": ModuleRecipe(AttentionSelector.ATT_PS, FFNSelector.FFN_PS, DiagonalSelector.ON),
    "MISO_ModelDriven":ModuleRecipe(AttentionSelector.ATT_PS, FFNSelector.FFN_PS, DiagonalSelector.OFF),
    "CHEST": ModuleRecipe(AttentionSelector.ATT, FFNSelector.FFN, DiagonalSelector.OFF),
    "SIGDET":ModuleRecipe(AttentionSelector.ATT_PS, FFNSelector.FFN_PS, DiagonalSelector.OFF),
}


def get_module_recipe(task_name: str) -> ModuleRecipe:
    if task_name not in TASK_TO_MODULE_RECIPE:
        raise KeyError(f"Unsupported task '{task_name}'. Please extend TASK_TO_MODULE_RECIPE first.")
    return TASK_TO_MODULE_RECIPE[task_name]


def uses_nested_attention(module_recipe: ModuleRecipe) -> bool:
    return module_recipe.attention_selector in {
        AttentionSelector.NATT,
        AttentionSelector.NATT_PS,
    }


def uses_diagonal_module(module_recipe: ModuleRecipe) -> bool:
    return module_recipe.diagonal_selector == DiagonalSelector.ON

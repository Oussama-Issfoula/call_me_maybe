from src.parsing import Function
from src.build_prompt import build_prompt
from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from itertools import count
from typing import Any

model = Small_LLM_Model()


def token_valid(
    list_function_name: list[str],
    gene_token: str,
    index: int,
) -> list[int]:
    """Return token ids still valid at this generation step.
        A candidate name stays valid only if:
    - it still starts with what we already generated (gene_token)
    - it actually still has a token at this position
        (some names are shorter than others once tokenized)
    """

    valid: list[int] = []
    for fun in list_function_name:
        if not fun.startswith(
            gene_token
        ):
            continue
        fun_tokens = model.encode(fun).tolist()[0]
        if index >= len(fun_tokens):
            continue
        valid.append(fun_tokens[index])

    return valid


def next_token(logits: list[float], valid_token: list[int]) -> int:
    """Pick the token id with the highest logit, among valid_token only."""

    if not valid_token:
        raise ValueError("no valid token left")

    best_token = valid_token[0]
    best_score = logits[best_token]
    for token in valid_token[1:]:
        if logits[token] > best_score:
            best_score = logits[token]
            best_token = token
    return best_token


def start_generate(prompt: str, function: list[Function]) -> Any:
    """
    Generate only the function name, token by token,
    using constrained decoding.
    """
    tokens = model.encode(prompt).tolist()[0]
    name_func = [fun.name for fun in function]
    name_func.append("fn_unknown")

    token_generate: list[int] = []

    for i in count():
        decoded_so_far = model.decode(token_generate)
        if decoded_so_far in name_func:
            break
        logits = model.get_logits_from_input_ids(tokens)
        candidates = token_valid(name_func, decoded_so_far, i)

        try:
            next_tok = next_token(logits, candidates)
        except ValueError:
            return "fn_unknown"

        token_generate.append(next_tok)
        tokens.append(next_tok)

    return model.decode(token_generate)


def build_p(prompt: str, functions: list[Function]) -> str:
    """
    Build the full prompt for function name selection.
    """
    return build_prompt(prompt, functions)

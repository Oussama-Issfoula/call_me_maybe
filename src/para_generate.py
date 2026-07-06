from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from itertools import count

model = Small_LLM_Model()


def generate_para(para_prompt: str) -> str:
    """Generate parameter values by letting the model run freely until '}'.

    The prompt already contains few-shot examples and the function schema,
    so the model is strongly guided toward valid JSON output.

    Args:
        para_prompt: The fully built prompt for parameter extraction.

    Returns:
        A string containing the raw JSON object (e.g. '{"a": 40, "b": 2}').
    """
    tokens = model.encode(para_prompt).tolist()[0]

    result: str = ""

    for _ in count():
        logits = model.get_logits_from_input_ids(tokens)

        next_tok = logits.index(max(logits))

        tokens.append(next_tok)

        tokens_str = model.decode(next_tok)

        result += tokens_str

        if "}" in result:
            break

    return result


# "a": 265, "b": 345

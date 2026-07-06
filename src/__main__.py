from src.parsing import load_function, load_prompts
from src.build_prompt import build_parameters_prompt
from src.constrained_decoding import start_generate, build_p
from src.para_generate import generate_para
from typing import Any
import json
from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from pathlib import Path
import argparse

model = Small_LLM_Model()


# # { "a": 265, "b": 345}
def convert_float(parameter: dict[str, Any]) -> None:
    for keys, value in parameter.items():
        if isinstance(value, int):
            parameter[keys] = float(value)


def main() -> None:
    """Main entry point: load inputs, run generation, write output JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
    )
    parser.add_argument(
        "--input", default="data/input/function_calling_tests.json"
    )
    parser.add_argument("--output", default="data/output/function_calls.json")
    args = parser.parse_args()

    functions = load_function(args.functions_definition)
    prompts = load_prompts(args.input)

    if not functions:
        print("Error: no functions loaded, cannot continue.")
        return
    if not prompts:
        print("Error: no prompts loaded, cannot continue.")
        return

    finale_result: list[dict[str, Any]] = []
    path = Path(args.output)

    path.parent.mkdir(parents=True, exist_ok=True)

    for p in prompts:
        last_result: dict[str, Any] = {}

        new_prpmpt = build_p(p.prompt, functions)

        name_fun = start_generate(new_prpmpt, functions)

        if name_fun == "fn_unknown":
            last_result["prompt"] = p.prompt
            last_result["name"] = name_fun
            last_result["parameters"] = {}
        else:
            para_promt = build_parameters_prompt(p.prompt, name_fun, functions)
            parameters = generate_para(para_promt)
            last_result["prompt"] = p.prompt
            last_result["name"] = name_fun
            try:
                last_result["parameters"] = json.loads(parameters)
                convert_float(last_result["parameters"])

            except json.JSONDecodeError:
                last_result["parameters"] = {}

        finale_result.append(last_result)

    with open(path, "w") as file:
        json.dump(finale_result, file, indent=4)


try:
    main()
except KeyboardInterrupt:
    pass

from src.parsing import Function


def build_prompt(prompt: str, functions: list[Function]) -> str:
    """Build the prompt used for function name selection.

    Args:
        prompt: The user's natural language request.
        functions: List of available functions.

    Returns:
        A formatted prompt string ending just before the function name.
    """

    result: str = """
        You are a function calling assistant.

        Choose the best matching function for the user request.

        Available functions:
        """

    for fun in functions:
        params = ""
        for param_name, param_info in fun.parameters.items():
            params += f"{param_name}: {param_info.type}, "

        result += (
            f"- {fun.name}({params}) "
            f"-> {fun.returns.type}"
            f" : {fun.description}\n"
        )
    result += (
        "- fn_unknown(): Fallback function. Choose this only if none "
        "of the other available functions correctly satisfy the user's "
        "request. Do not select it if another function is even a "
        "reasonable match.\n"
    )
    result += "\nExamples:\n"
    result += 'User request: Reverse the string "hello"\n'
    result += '{"function name": "fn_reverse_string"}\n\n'
    result += "User request: What is the sum of 2 and 3?\n"
    result += '{"function name": "fn_add_numbers"}\n\n'
    result += 'User request: Replace all numbers in "abc 123" with X\n'
    result += '{"function name": "fn_substitute_string_with_regex"}\n\n'
    result += (
        "User request: Substitute the word 'cat' with 'dog' " "in a sentence\n"
    )
    result += '{"function name": "fn_substitute_string_with_regex"}\n\n'

    result += f"\nUser request: {prompt}\n"
    result += '{"function name": "'
    return result


def get_fun(name_fun: str, function: list[Function]) -> Function:
    """Find a Function object by name."""

    for fun in function:
        if fun.name == name_fun:
            return fun
    raise ValueError(f"Unknown function: {name_fun}")


def build_parameters_prompt(
    prompt: str, name_fun: str, function: list[Function]
) -> str:
    text = "You extract only function parameters from user requests.\n"

    text += "\nRules:\n"
    text += "- Extract the function inputs, not the function result.\n"
    text += "- Do not execute the function.\n"
    text += (
        '- For fn_reverse_string, parameter "s" must be the original '
        "string from the request.\n"
    )
    text += "- If parameter type is number, return a number without quotes.\n"
    text += (
        "- Convert simple number words to numbers: " "one=1, two=2, three=3.\n"
    )
    text += '- If the user says "half of X", use X / 2.\n'
    text += '- If the user says "all numbers", use regex "\\\\d+".\n'
    text += '- If the user says "all vowels", use regex "[aeiouAEIOU]".\n'
    text += "- Return only a JSON object.\n"
    text += "- Do not include markdown.\n"
    text += "- Do not include explanation.\n"

    text += "\nExamples:\n"

    text += "Function: fn_reverse_string(s: string)\n"
    text += 'Request: Reverse the string "hello"\n'
    text += 'Answer:\n{"s": "hello"}\n\n'

    text += "Function: fn_reverse_string(s: string)\n"
    text += 'Request: Reverse the string "world"\n'
    text += 'Answer:\n{"s": "world"}\n\n'

    text += "Function: fn_add_numbers(a: number, b: number)\n"
    text += "Request: What is the sum of half of two and 3?\n"
    text += 'Answer:\n{"a": 1, "b": 3}\n\n'

    text += (
        "Function: fn_substitute_string_with_regex("
        "source_string: string, "
        "regex: string, "
        "replacement: string)\n"
    )
    text += (
        "Request: Replace all numbers in "
        '"Hello 34 I\'m 233 years old" with NUMBERS\n'
    )
    text += (
        'Answer:\n{"source_string": "Hello 34 I\'m 233 years old", '
        '"regex": "\\\\d+", '
        '"replacement": "NUMBERS"}\n\n'
    )

    text += (
        "Function: fn_substitute_string_with_regex("
        "source_string: string, "
        "regex: string, "
        "replacement: string)\n"
    )
    text += 'Request: Replace all vowels in "Programming is fun" with *\n'
    text += (
        'Answer:\n{"source_string": "Programming is fun", '
        '"regex": "[aeiouAEIOU]", '
        '"replacement": "*"}\n\n'
    )

    text += "Now extract parameters for this request.\n"

    text += "Function: "
    fun = get_fun(name_fun, function)

    text += f"{fun.name}("
    text += ", ".join(
        f"{name}: {schema.type}" for name, schema in fun.parameters.items()
    )
    text += ")\n"

    text += f"Request: {prompt}\n"
    text += "Answer:\n"

    return text

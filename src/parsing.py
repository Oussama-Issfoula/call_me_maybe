from pydantic import BaseModel
from typing import Dict
import json


class Prompt(BaseModel):
    """Represents a single user prompt from the input file."""

    prompt: str


class Parameter(BaseModel):
    """Represents a single function parameter with its type."""

    type: str


class Function(BaseModel):
    """Represents a callable function with its schema."""

    name: str
    description: str
    parameters: Dict[str, Parameter]
    returns: Parameter


def load_function(path: str) -> list[Function]:
    """Load and parse function definitions from a JSON file.

    Args:
        path: Path to the functions_definition.json file.

    Returns:
        List of Function objects, or empty list on error.
    """
    try:
        with open(path, "r") as f:
            data = json.load(f)

    except FileNotFoundError:
        print(f"Error: file {path} not found")
        return []
    except json.JSONDecodeError:
        print(f"Error: file {path} is not valid JSON")
        return []

    return [Function(**item) for item in data]


def load_prompts(path: str) -> list[Prompt]:
    """Load and parse user prompts from a JSON file.

    Args:
        path: Path to the function_calling_tests.json file.

    Returns:
        List of Prompt objects, or empty list on error.
    """
    try:
        with open(path, "r") as f:
            data = json.load(f)

    except FileNotFoundError:
        print(f"Error: file {path} is not found")
        return []
    except json.JSONDecodeError:
        print(f"Error: file {path} is not valid JSON")
        return []

    return [Prompt(**item) for item in data]

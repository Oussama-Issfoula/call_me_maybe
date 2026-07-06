*This project has been created as part of the 42 curriculum by oissfoul.*

# call me maybe — Function Calling with a Small LLM

## Description

**call me maybe** is a Python tool that turns natural-language requests into structured, machine-executable function calls, using nothing bigger than a 0.6B-parameter model (`Qwen/Qwen3-0.6B`).

Given a prompt such as:

```
"What is the sum of 40 and 2?"
```

the program does **not** answer "42". Instead, it outputs the function that should be called and its typed arguments:

```json
{
  "prompt": "What is the sum of 40 and 2?",
  "name": "fn_add_numbers",
  "parameters": {"a": 40.0, "b": 2.0}
}
```

Small models are unreliable at producing valid JSON on their own. To fix this, the program manipulates the model's raw output logits during generation (constrained/guided decoding) instead of hoping the model "gets it right" from a prompt alone. The project reads a list of prompts and a list of available function definitions, and produces a single JSON file mapping every prompt to the function call it corresponds to.

## Instructions

### Requirements

- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/) for dependency and virtual-environment management
- The `llm_sdk` package (included in this repository under `llm_sdk/`), which wraps the `Qwen/Qwen3-0.6B` model

### Installation

```bash
make install
# equivalent to: uv sync
```

This creates a virtual environment and installs `numpy`, `pydantic`, and `llm_sdk` (which itself pulls in `torch`, `transformers`, etc.). The first run will also download the `Qwen/Qwen3-0.6B` weights from the Hugging Face Hub.

### Running

```bash
make run
# equivalent to: uv run python -m src
```

By default the program reads:
- `data/input/functions_definition.json` — the available functions
- `data/input/function_calling_tests.json` — the natural-language prompts

and writes its result to `data/output/function_calls.json`.

You can override any of these paths:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

### Other Makefile targets

| Target             | Description                                                |
|--------------------|-------------------------------------------------------------|
| `make install`     | Install dependencies with `uv sync`                          |
| `make run`         | Run the program                                              |
| `make debug`       | Run the program under `pdb`                                  |
| `make lint`        | Run `flake8` and `mypy` with the required flags               |
| `make lint-strict` | Run `flake8` and `mypy --strict`                              |
| `make clean`       | Remove `__pycache__`, `.mypy_cache`, `.pytest_cache`, etc.     |

## Algorithm Explanation

The pipeline is split into two generation stages, both driven by the `llm_sdk.Small_LLM_Model` wrapper (`encode`, `decode`, `get_logits_from_input_ids`):

### 1. Function name selection — constrained decoding

This is the core constrained-decoding step (`src/constrained_decoding.py`):

1. A prompt listing all available functions (name, parameters, return type, description) plus a few worked examples is built (`src/build_prompt.py`), ending right where the function name should start.
2. The model is asked for logits over the *next* token only.
3. Instead of letting the model pick freely, the decoder computes, at every step, the set of function names (including a `fn_unknown` fallback) that are still consistent with what has been generated so far, and keeps only the token(s) that continue one of those valid names.
4. Among that restricted set, the highest-logit token is chosen — every other token is effectively excluded, the equivalent of setting its logit to `-inf`.
5. This repeats token by token until the string generated so far exactly matches one of the known function names.

Because the set of valid continuations shrinks to "still a prefix of a real function name" at every step, the model is structurally **unable** to hallucinate a function that doesn't exist — the output is always one of the names declared in `functions_definition.json`, or `fn_unknown` if nothing fits.

### 2. Parameter extraction

Once a function is selected, a second prompt is built (`build_parameters_prompt`) containing the function's parameter schema, extraction rules (e.g. converting number words, handling "half of X", regex hints for "all numbers"/"all vowels"), and few-shot examples. The model then generates tokens greedily until a closing `}` is produced (`src/para_generate.py`), and the result is parsed as JSON. Integer values are normalized to floats to match the expected numeric schema before being written to the output file.

### 3. Output

For every prompt, the program appends an object with `prompt`, `name`, and `parameters` to a list, and writes the whole list as a single JSON array to the output file.

## Design Decisions

- **Two-stage generation**: separating "which function" from "which arguments" keeps each generation prompt small and focused, and keeps the constrained-decoding logic for function names simple (it only has to reason about a closed list of names).
- **`fn_unknown` fallback**: guarantees the pipeline always produces a result, even for prompts that don't match any declared function, rather than crashing or returning a hallucinated name.
- **`pydantic` models** (`Prompt`, `Function`, `Parameter`) validate and parse `functions_definition.json` and `function_calling_tests.json`, rejecting malformed entries early with clear errors instead of failing deep inside the generation logic.
- **Graceful degradation on bad JSON**: if the parameter-extraction stage produces something that isn't valid JSON, the program falls back to an empty `parameters` object for that prompt instead of crashing the whole run.
- **No private `llm_sdk` members are used** — only the public `encode`, `decode`, and `get_logits_from_input_ids` methods are called from `src/`.

## Performance Analysis

- **Function selection reliability**: since only tokens consistent with a real function name can ever be picked, the function-name output is always one of the declared functions (or `fn_unknown`) — never an invalid or hallucinated name.
- **Parameter JSON validity**: parameter extraction currently relies on a carefully engineered few-shot prompt and greedy decoding rather than a token-level schema constraint, so it is not mathematically guaranteed to produce valid JSON on every prompt; a `json.JSONDecodeError` is caught and handled by returning an empty object for that entry.
- **Speed**: with `Qwen/Qwen3-0.6B` on CPU, a full pass over a few dozen prompts (two short generations each) completes well within a few minutes; using a GPU/MPS device (auto-detected by `llm_sdk`) speeds this up further.

## Challenges Faced

- **Aligning "constrained decoding" with two very different sub-tasks**: restricting generation to a *closed* set of function names is a simple prefix-matching problem, but restricting generation to an *open-ended* schema (arbitrary strings and numbers) is significantly harder to constrain at the token level. The function-name stage implements true logit-level constrained decoding; the parameter stage currently relies on strong prompting and greedy decoding with a JSON-parsing safety net rather than full schema-level token constraints — a known limitation to revisit.
- **Tokenizer quirks**: subword tokenization means one function name can be split into a different number of tokens than another candidate of similar length, so the decoder has to check, at every step, whether a candidate name even *has* a token at the current position before considering it valid.
- **Numeric type mismatches**: the model naturally emits integers (`2`) where the schema expects a `number`/float type, which is handled by normalizing integer parameter values to floats after parsing.

## Testing Strategy

- The provided `data/input/functions_definition.json` and `data/input/function_calling_tests.json` files were used as the primary test fixtures, covering multiple function signatures (numeric, string, and regex-based functions) and varied natural-language phrasings.
- Input files are validated through `pydantic` models before any generation happens, so malformed or missing files are caught immediately with a clear message instead of crashing later.
- The output file was manually inspected to confirm it is valid JSON and that every entry's `name` and `parameters` match the schema declared for that function.
- Edge cases exercised: prompts that don't match any function (`fn_unknown` fallback), prompts requiring simple arithmetic on written-out numbers, and string-manipulation prompts requiring regex parameters.

## Example Usage

```bash
$ make install
$ make run
```

Given this `data/input/function_calling_tests.json`:

```json
[
  {"prompt": "What is the sum of 2 and 3?"},
  {"prompt": "Reverse the string 'hello'"}
]
```

and this `data/input/functions_definition.json`:

```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
    "returns": {"type": "number"}
  },
  {
    "name": "fn_reverse_string",
    "description": "Reverse a string and return the reversed result.",
    "parameters": {"s": {"type": "string"}},
    "returns": {"type": "string"}
  }
]
```

the program produces `data/output/function_calls.json`:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {"s": "hello"}
  }
]
```

## Resources

- [Hugging Face — Text generation strategies](https://huggingface.co/docs/transformers/generation_strategies) — background on the decoding strategies (greedy, sampling, beam search) that constrained decoding builds on.
- [Hugging Face — `Qwen/Qwen3-0.6B` model card](https://huggingface.co/Qwen/Qwen3-0.6B) — the model used in this project.
- [Pydantic documentation](https://docs.pydantic.dev/) — used for validating input JSON files.
- [OpenAI — Function calling guide](https://platform.openai.com/docs/guides/function-calling) — conceptual reference for how function calling is typically exposed to LLMs.
- General background reading on grammar-constrained / structured decoding (the ideas behind libraries such as `outlines` and `guidance`) informed the design, even though those libraries were not used, per the project's constraints.

### AI Usage Disclosure

AI assistance was used during this project for:
- Explaining the theory behind constrained decoding (logit masking, token-by-token validation against a schema) before implementation.
- Reviewing and debugging the tokenizer-alignment logic in the function-name selection loop.
- Drafting and refining this `README.md`.

All AI-suggested code and explanations were reviewed, tested, and understood before being included in or influencing the final implementation.
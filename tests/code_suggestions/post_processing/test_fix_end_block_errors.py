# pylint: disable=file-naming-for-tests
import pytest

from ai_gateway.code_suggestions.processing import LanguageId
from ai_gateway.code_suggestions.processing.post.ops import (
    fix_end_block_errors,
    fix_end_block_errors_legacy,
)

PYTHON_SAMPLE_1 = (
    # prefix
    's = "text',
    # completion
    '"',
    # suffix
    '"\ndef print_hello():\n\tprint("hello")',
)

PYTHON_SAMPLE_2 = (
    # prefix, contains the error
    "s = 'text''\ns = 'text",
    # completion
    "'",
    # suffix
    "'\ndef print_hello():\n\tprint('hello')",
)

PYTHON_SAMPLE_3 = (
    # prefix
    "def say_hi(s: str",
    # completion
    "):",
    # suffix
    "):",
)

PYTHON_SAMPLE_4 = (
    # prefix
    "def say_hi(s: str",
    # completion
    "v: int):",
    # suffix
    "):",
)

GOLANG_SAMPLE_1 = (
    # prefix
    'func printHello() {\n\tfmt.Println("hello")\n',
    # completion
    "}",
    # suffix
    "}",
)

GOLANG_SAMPLE_2 = (
    # prefix
    'func printHello() {\n\tfmt.Println("hello")\n',
    # completion
    "}}",
    # suffix
    "}",
)

GOLANG_SAMPLE_3 = (
    # prefix
    'func printHello() {\n\tfmt.Println("hello")\n',
    # completion
    '\tfmt.Println("hello")\n}',
    # suffix
    "}",
)

GOLANG_SAMPLE_4 = (
    # prefix
    'func printHello() {\n\tfmt.Println("hello")\n',
    # completion
    '\tfmt.Println("hello")\n',
    # suffix
    "}\n\nfunc printHello() {\n\tfmt.Println('hello')\n",
)

RUBY_SAMPLE_1 = (
    # prefix
    "def print_hello\n\t",
    # completion
    "puts 'hello'\nend",
    # suffix
    "\nend",
)

RUBY_SAMPLE_2 = (
    # prefix
    "def print_hello(\n\t",
    # completion has extra end block
    "puts 'hello'\nend",
    # suffix
    "\nend",
)

RUBY_SAMPLE_3 = (
    # prefix has error
    "def print_hello(\n\t",
    # completion
    "puts 'hello'",
    # suffix
    "\nend",
)


PYTHON_IF_STATEMENT_SAMPLE = (
    # prefix
    "if (",
    # completion
    "x > 0 && y < 10):",
    # suffix
    "):\n    print('Hello')",
)

PYTHON_FUNCTION_SAMPLE = (
    # prefix
    "def my_function(",
    # completion
    "x: int, y: str):",
    # suffix
    "):\n    print('Hello')",
)

GO_IF_STATEMENT_SAMPLE = (
    # prefix
    "if (",
    # completion
    "x > 0 && y < 10) {",
    # suffix
    ") {\n    fmt.Println('Hello')\n}",
)

GO_FUNCTION_SAMPLE = (
    # prefix
    "func myFunction(",
    # completion
    "x int, y string) {",
    # suffix
    ") {\n    fmt.Println('Hello')\n}",
)

RUBY_IF_STATEMENT_SAMPLE = (
    # prefix
    "if (",
    # completion
    "x > 0 && y < 10)",
    # suffix
    ")\n  puts 'Hello'\nend",
)

RUBY_METHOD_SAMPLE = (
    # prefix
    "def my_method(",
    # completion
    "x, y)",
    # suffix
    ")\n  puts 'Hello'\nend",
)


@pytest.mark.parametrize(
    ("code_sample", "lang_id", "expected_completion"),
    [
        # completion has extra end block; the current approach can fix the error
        (PYTHON_SAMPLE_1, LanguageId.PYTHON, ""),
        # prefix contains errors; completion extra end block cannot be trimmed
        (PYTHON_SAMPLE_2, LanguageId.PYTHON, "'"),
        # completion has unnecessary end blocks, we're able to trim it
        (PYTHON_SAMPLE_3, LanguageId.PYTHON, ""),
        # completion causes errors unrelated to extra end blocks, it is not fixed
        (PYTHON_SAMPLE_4, LanguageId.PYTHON, "v: int"),
        # completion has extra end block; the current approach can fix the error
        (GOLANG_SAMPLE_1, LanguageId.GO, ""),
        # completion contains the error; the current approach is not able to fix the error in one attempt
        (GOLANG_SAMPLE_2, LanguageId.GO, "}}"),
        # completion has extra end block; the current approach can fix the error
        (GOLANG_SAMPLE_3, LanguageId.GO, '\tfmt.Println("hello")\n'),
        # completion is correct; no post-processing done
        (GOLANG_SAMPLE_4, LanguageId.GO, '\tfmt.Println("hello")\n'),
        # completion has extra end block; the current approach can trim the end block
        (RUBY_SAMPLE_1, LanguageId.RUBY, "puts 'hello'\n"),
        # the prefix has an error; completion extra end block cannot be trimmed
        (RUBY_SAMPLE_2, LanguageId.RUBY, "puts 'hello'\nend"),
        # completion is correct; no post-processing done
        (RUBY_SAMPLE_3, LanguageId.RUBY, "puts 'hello'"),
    ],
)
@pytest.mark.asyncio
async def test_fix_end_block_errors_legacy(
    code_sample: tuple, lang_id: LanguageId, expected_completion: str
):
    prefix, completion, suffix = code_sample
    actual_completion = await fix_end_block_errors_legacy(
        prefix, completion, suffix, lang_id=lang_id
    )

    assert actual_completion == expected_completion


@pytest.mark.parametrize(
    ("code_sample", "lang_id", "expected_completion"),
    [
        # completion has extra end block; the current approach can fix the error
        (PYTHON_SAMPLE_1, LanguageId.PYTHON, ""),
        # prefix contains errors;
        # the current approach removes extra content since the error is unrelated to the completion
        (PYTHON_SAMPLE_2, LanguageId.PYTHON, ""),
        # completion has unnecessary end blocks, we're able to trim it
        (PYTHON_SAMPLE_3, LanguageId.PYTHON, ""),
        # completion causes errors unrelated to extra end blocks, it is not fixed
        (PYTHON_SAMPLE_4, LanguageId.PYTHON, "v: int"),
        # completion has extra end block; the current approach can fix the error
        (GOLANG_SAMPLE_1, LanguageId.GO, ""),
        # the completion contains 2 extra end blocks; the current approach can fix the error
        (GOLANG_SAMPLE_2, LanguageId.GO, ""),
        # completion has extra end block; the current approach can fix the error
        (GOLANG_SAMPLE_3, LanguageId.GO, '\tfmt.Println("hello")'),
        # completion is correct
        (GOLANG_SAMPLE_4, LanguageId.GO, '\tfmt.Println("hello")\n'),
        # completion has extra end block; the current approach can trim the end block and trailing spaces
        (RUBY_SAMPLE_1, LanguageId.RUBY, "puts 'hello'"),
        # the prefix has an error; the current approach can trim the end block and trailing spaces
        (RUBY_SAMPLE_2, LanguageId.RUBY, "puts 'hello'"),
        # completion is correct; no post-processing done
        (RUBY_SAMPLE_3, LanguageId.RUBY, "puts 'hello'"),
        (PYTHON_IF_STATEMENT_SAMPLE, LanguageId.PYTHON, "x > 0 && y < 10"),
        (PYTHON_FUNCTION_SAMPLE, LanguageId.PYTHON, "x: int, y: str"),
        (GO_IF_STATEMENT_SAMPLE, LanguageId.GO, "x > 0 && y < 10"),
        (GO_FUNCTION_SAMPLE, LanguageId.GO, "x int, y string"),
        (RUBY_IF_STATEMENT_SAMPLE, LanguageId.RUBY, "x > 0 && y < 10"),
        (RUBY_METHOD_SAMPLE, LanguageId.RUBY, "x, y"),
    ],
)
@pytest.mark.asyncio
async def test_fix_end_block_errors(
    code_sample: tuple, lang_id: LanguageId, expected_completion: str
):
    prefix, completion, suffix = code_sample
    actual_completion = await fix_end_block_errors(
        prefix, completion, suffix, lang_id=lang_id
    )

    assert actual_completion == expected_completion


@pytest.mark.parametrize(
    ("prefix", "completion", "suffix"),
    [
        ("def f():\n    if a:\n", "        b = 1\n        c = 2\n", "        }\nfoo()"),
        ("def f():\n", "    x = 1\n    y  =  2", "  ab\ncd"),
    ],
)
@pytest.mark.asyncio
async def test_fix_end_block_errors_keeps_completion_when_suffix_starts_with_whitespace(
    prefix: str, completion: str, suffix: str
):
    actual_completion = await fix_end_block_errors(
        prefix, completion, suffix, lang_id=LanguageId.PYTHON
    )

    assert actual_completion == completion


@pytest.mark.asyncio
async def test_fix_end_block_errors_trims_at_first_suffix_line_with_leading_whitespace():
    prefix = "func f() {\n    if a {\n"
    completion = "        b()\n        c()\n    }"
    suffix = "    }\n}"

    actual_completion = await fix_end_block_errors(
        prefix, completion, suffix, lang_id=LanguageId.GO
    )

    assert actual_completion == "        b()\n        c()"


@pytest.mark.asyncio
async def test_fix_end_block_errors_keeps_closing_brace_of_nested_block():
    prefix = (
        "class A {\n"
        "    int sum(int[] xs) {\n"
        "        int total = 0;\n"
        "        for (int x : xs) {\n"
    )
    completion = "            if (x > 0) {\n                total += x;\n            }"
    suffix = "        }\n        return total;\n    }\n}\n"

    actual_completion = await fix_end_block_errors(
        prefix, completion, suffix, lang_id=LanguageId.JAVA
    )

    assert actual_completion == completion


@pytest.mark.parametrize(
    ("prefix", "completion", "suffix", "lang_id", "expected_completion"),
    [
        # a repeat after code on the same line still counts
        ("foo(\n", "  a,\n  b);", ");\n", LanguageId.JS, "  a,\n  b"),
        # a deeper match is skipped, and an earlier repeat is cut
        (
            "function f() {\n  if (a) {\n",
            "    b();\n  }\n  if (c) {\n    d();\n    }",
            "  }\n}\n",
            LanguageId.JS,
            "    b();",
        ),
        # a repeat of the closing line of the cursor's block, cursor after code
        (
            "class A {\n    void f(int x) {\n        if (x > 0) {",
            "\n            x++;\n        }",
            "}\n    }\n}\n",
            LanguageId.JAVA,
            "\n            x++;",
        ),
        (
            "def f():\n    x = foo(",
            "\n        a,\n        b,\n    )",
            ")\n    return x\n",
            LanguageId.PYTHON,
            "\n        a,\n        b,",
        ),
        # a closing line with code after it is not a repeat, cursor after code
        (
            "class A {\n    void f(int x) {\n        if (x > 0) {",
            "\n            x++;\n        } else {\n            x--;\n        ",
            "}\n    }\n}\n",
            LanguageId.JAVA,
            "\n            x++;\n        } else {\n            x--;\n        ",
        ),
        # a repeat indented less than the cursor, cursor after indentation
        (
            "class A {\n    void f() {\n        int x = 1;\n        ",
            "x++;\n    }",
            "}\n}\n",
            LanguageId.JAVA,
            "x++;",
        ),
        # a nested closing line at the cursor's indentation, cursor after indentation
        (
            "class A {\n    void f(int x) {\n        ",
            "if (x > 0) {\n            x++;\n        }",
            "}\n}\n",
            LanguageId.JAVA,
            "if (x > 0) {\n            x++;\n        }",
        ),
        # a suffix line that starts with a newline matches after a blank line
        (
            "def print_hello\n\t",
            "puts 'hello'\n\t\nend",
            "\nend",
            LanguageId.RUBY,
            "puts 'hello'",
        ),
    ],
)
@pytest.mark.asyncio
async def test_fix_end_block_errors_matches_suffix_line_by_indentation(
    prefix: str,
    completion: str,
    suffix: str,
    lang_id: LanguageId,
    expected_completion: str,
):
    actual_completion = await fix_end_block_errors(
        prefix, completion, suffix, lang_id=lang_id
    )

    assert actual_completion == expected_completion

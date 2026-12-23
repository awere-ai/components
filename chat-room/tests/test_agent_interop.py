import ast
from pathlib import Path


def test_room_uses_the_public_agent_testing_api():
    project = Path(__file__).resolve().parents[1]
    package = "awere_ai_llm_agent"
    for folder in ("tests",):
        for path in (project / folder).rglob("*.py"):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(alias.name.split(".")[0] != package for alias in node.names), path
                if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == package:
                    assert node.module == f"{package}.testing", path
                    assert [alias.name for alias in node.names] == ["PromptChecker"], path

            for scope in (tree, *[node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]):
                imports_checker = any(
                    isinstance(node, ast.ImportFrom) and node.module == f"{package}.testing"
                    for node in scope.body
                )
                uses_fixture = isinstance(scope, ast.FunctionDef) and any(
                    arg.arg == "agent_checker" for arg in scope.args.args
                )
                if imports_checker or uses_fixture:
                    for node in ast.walk(scope):
                        if isinstance(node, ast.Attribute):
                            assert not node.attr.startswith("_"), f"{path}:{node.lineno}: {node.attr}"

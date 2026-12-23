import pytest

from examples.llm.support import EXAMPLES


@pytest.fixture
def readme_block():
    def block(example, heading, language):
        readme = (EXAMPLES / example / "README.md").read_text()
        section = readme.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]
        return section.split(f"```{language}\n", 1)[1].split("\n```", 1)[0]

    return block

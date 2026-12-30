import re

from bs4 import BeautifulSoup
from markdownify import markdownify


class ScientificHTMLExtractor:
    def __init__(self):
        self.eq_counter = 1

    def extract(self, html: str) -> str:
        soup = BeautifulSoup(html, "lxml")
        for script in soup.find_all("script", type=re.compile(r"math/tex")):
            latex = script.get_text(strip=True)

            replacement = f"\n<EQUATION_{self.eq_counter}>\n$$\n{latex}\n$$\n"

            script.replace_with(soup.new_string(replacement))

            self.eq_counter += 1

        for ann in soup.find_all("annotation", {"encoding": "application/x-tex"}):
            latex = ann.get_text(strip=True)

            replacement = f"\n<EQUATION_{self.eq_counter}>\n$$\n{latex}\n$$\n"

            if ann.parent:
                ann.parent.replace_with(soup.new_string(replacement))

            self.eq_counter += 1

        for math in soup.find_all("math"):
            replacement = f"\n<MATHML_{self.eq_counter}>\n{str(math)}\n"

            math.replace_with(soup.new_string(replacement))

            self.eq_counter += 1

        for sup in soup.find_all("sup"):
            sup.replace_with(f"^({sup.get_text(strip=True)})")

        for sub in soup.find_all("sub"):
            sub.replace_with(f"_({sub.get_text(strip=True)})")

        for tag in soup.find_all(["style", "noscript", "iframe", "canvas"]):
            tag.decompose()

        for script in soup.find_all("script"):
            script.decompose()

        markdown = markdownify(str(soup), heading_style="ATX")

        markdown = re.sub(r"\n{3,}", "\n\n", markdown)

        markdown = re.sub(r"[ \t]+", " ", markdown)

        return markdown.strip()

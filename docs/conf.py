"""Build the tutorials and API reference from this checkout."""

import inspect
import re
import sys
from pathlib import Path
from typing import Any, Unpack, get_args, get_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

project = "Tianshou"
version = "3.0"
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosectionlabel",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.doctest",
    "sphinx_copybutton",
]
root_doc = "docs/index"
include_patterns = [
    "docs/**.rst",
    "docs/tutorials/*.md",
    "spec/**.md",
    "examples/README.md",
    "PLAN.md",
]
myst_heading_anchors = 4
myst_enable_extensions = ["dollarmath"]
html_theme = "furo"
html_title = f"{project} {version}"
html_show_copyright = False
html_logo = "_static/images/tianshou-logo.png"
html_static_path = ["_static"]
html_css_files = ["tianshou.css"]
html_theme_options = {
    "sidebar_hide_name": True,
    "light_css_variables": {"color-brand-primary": "#11618c", "color-brand-content": "#11618c"},
    "dark_css_variables": {"color-brand-primary": "#78d8dc", "color-brand-content": "#78d8dc"},
}
copybutton_exclude = ".linenos, .gp, .go"
autosectionlabel_prefix_document = True
add_module_names = False
autodoc_member_order = "bysource"
autodoc_preserve_defaults = True
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented_params"
napoleon_numpy_docstring = False
napoleon_use_ivar = True
napoleon_attr_annotations = False
nitpicky = True
nitpick_ignore_regex = [
    ("py:class", r"(collections\.abc|numpy|torch|tianshou\._types)\..+"),
    ("py:class", r"T|Columns|Env|tianshou\.policy\.returns\.GoalReward"),
]


def document_constructor(
    app: Any, what: str, name: str, obj: Any, options: Any, lines: list[str]
) -> None:
    """Check constructor arguments after Napoleon and link forwarded keywords to their owners."""
    if what != "class":
        return
    params = inspect.signature(obj).parameters
    documented = re.findall(r"^:param [\\*]*(\w+):", "\n".join(lines), re.MULTILINE)
    if not documented:
        if "__init__" not in vars(obj):
            return
        documented = re.findall(r"^:ivar (\w+):", "\n".join(lines), re.MULTILINE)
    if sorted(documented) != sorted(params):
        raise ValueError(f"{name} documents {documented}, expected {list(params)}")
    # Omit private types from the public parameter list.
    start = next((i for i, line in enumerate(lines) if line.startswith(":param ")), 0)
    if name == "tianshou.data.Collector":
        lines.insert(start, ":type env:")
    opts = params.get("opts")
    if opts is None or get_origin(opts.annotation) is not Unpack:
        return
    keys = set(get_args(opts.annotation)[0].__annotations__)
    lines.insert(start, r":type \*\*opts:")
    lines.extend(["", "**Additional keyword arguments**", ""])
    for base in obj.__mro__[1:]:
        if "__init__" not in vars(base):
            continue
        names = [key for key in inspect.signature(base).parameters if key in keys]
        if names:
            ref = (
                ":ref:`actor-critic-options`"
                if base.__name__ == "_ActorCritic"
                else f":class:`~{base.__module__}.{base.__name__}`"
            )
            lines.append(f"* {ref} — " + ", ".join(f"``{key}``" for key in names))
            keys.difference_update(names)
    if keys:
        raise ValueError(f"{name} has no documented constructor for {sorted(keys)}")


def setup(app: Any) -> None:
    app.connect("autodoc-process-docstring", document_constructor, priority=600)

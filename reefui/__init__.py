"""User-interface package for the REEF911 Streamlit app."""
from functools import wraps


def guarded(page):
    """Render a helpful empty state instead of a traceback when artifacts are missing."""
    @wraps(page)
    def run():
        from . import theme
        from .data import Missing
        try:
            page()
        except Missing as exc:
            theme.empty("This view needs the study artifacts",
                        f"<span class='mono'>{exc}</span> was not found. Run "
                        "<span class='mono'>python download_data.py</span> and then "
                        "<span class='mono'>python run_notebook.py</span> from the project root; "
                        "the app reads only what the notebook saves.")
    return run


def optional(section, *args, **kwargs):
    """Run one page section; if its artifact is missing, show an empty state for that section only."""
    from . import theme
    from .data import Missing
    try:
        return section(*args, **kwargs)
    except Missing as exc:
        theme.empty("Not available on this machine",
                    f"This panel reads <span class='mono'>{exc}</span>, which a local notebook run creates "
                    "(it is gitignored). The rest of the page still works.")

import pytest
from rebuild_page import TEMPLATE, rebuild


def test_rebuild_moves_data_into_the_template_and_is_repeatable():
    template = TEMPLATE.read_text(encoding="utf-8")
    page = template.replace("__SITE_DATA_JSON__", r'{"a":"<\/script \\1"}').replace("__FERMIN_IMG__", "data:x")
    assert rebuild(page, template) == page
    with pytest.raises(SystemExit):
        rebuild("<html></html>", template)

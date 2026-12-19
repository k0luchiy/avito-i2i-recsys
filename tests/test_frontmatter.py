import sys
from pathlib import Path

import hypotheses as hyp_tool
from avito_i2i.tracking.frontmatter import (
    dump_frontmatter,
    parse_frontmatter,
    replace_results_block,
    update_frontmatter,
)

ROOT = Path(__file__).resolve().parents[1]


def test_parse_template_frontmatter():
    template = (ROOT / "configs" / "_template_" / "README.md").read_text(encoding="utf-8")
    fm = parse_frontmatter(template)
    assert fm["id"] == "E-YYYYMMDD-slug"
    assert fm["status"] == "planned"
    assert fm["owner"] == ""
    assert fm["baseline"] is None
    assert fm["decision"] is None


def test_update_and_dump_frontmatter():
    text = "---\nid: E-1\nowner: a\ndecision: null # comment\n---\n# Body\n"
    updated = update_frontmatter(text, {"decision": "accepted", "val_ndcg": 0.123})
    fm = parse_frontmatter(updated)
    assert fm["id"] == "E-1"
    assert fm["decision"] == "accepted"
    assert fm["val_ndcg"] == 0.123
    assert "# Body" in updated
    assert "decision: accepted" in dump_frontmatter(fm)


def test_replace_results_block():
    text = "# T\n<!-- results:start -->\nold\n<!-- results:end -->\n"
    out = replace_results_block(text, "new\nlines")
    assert "old" not in out
    assert "<!-- results:start -->\nnew\nlines\n<!-- results:end -->" in out


def test_hypotheses_status_and_render():
    hyps = [
        {"id": "H-001", "title": "Первая", "Ожидание": "≥ 0.1", "Цена": "1ч"},
        {"id": "H-002", "title": "Вторая", "Ожидание": "", "Цена": ""},
    ]
    exps = [
        {"id": "E-20260101-a", "hypothesis": "H-001", "decision": "accepted", "val_ndcg": 0.15, "delta": 0.01},
        {"id": "E-20260102-b", "hypothesis": "H-002", "decision": None, "status": "running"},
    ]
    table = hyp_tool.render_table(hyps, exps)
    assert "H-001" in table and "подтверждена" in table
    assert "H-002" in table and "в работе" in table
    assert "+0.0100" in table
    assert hyp_tool.hypothesis_status([]) == "идея"


def test_quoted_hash_is_not_comment():
    text = (
        "---\n"
        'id: E-1\n'
        'title: "a # b" # комментарий снаружи\n'
        "single: 'x # y'\n"
        "owner: user # comment\n"
        "---\n"
        "# Body\n"
    )
    fm = parse_frontmatter(text)
    assert fm["title"] == "a # b"
    assert fm["single"] == "x # y"
    assert fm["owner"] == "user"


def test_parse_hypotheses_from_repo():
    parsed = hyp_tool.parse_hypotheses(ROOT / "HYPOTHESES.md")
    assert isinstance(parsed, list)

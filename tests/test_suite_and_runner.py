import json
from pathlib import Path

import yaml

from clinical_eval.cli import main
from clinical_eval.filters import exclude_topics
from clinical_eval.runner import run
from clinical_eval.suites.mcqa import MCQASuite, extract_choice
from clinical_eval.types import Item

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "data" / "smoke" / "mcqa.jsonl"


def test_extract_choice_variants():
    letters = ["A", "B", "C", "D"]
    assert extract_choice("B", letters) == "B"
    assert extract_choice("(C)", letters) == "C"
    assert extract_choice("Answer: D.", letters) == "D"
    assert extract_choice("I think it is a trick", letters) is None
    assert extract_choice("", letters) is None


def test_mcqa_scoring():
    suite = MCQASuite.from_jsonl("smoke", SMOKE)
    assert len(suite.items) == 12
    item = suite.items[0]
    assert suite.score(item, item.reference)[0] == 1.0
    wrong = next(x for x in "ABCD" if x != item.reference)
    assert suite.score(item, wrong)[0] == 0.0


def test_exclude_topics_counts():
    items = [
        Item("1", "about the liver"),
        Item("2", "about the femur"),
        Item("3", "LIVER again"),
    ]
    kept, report = exclude_topics(items, ["liver"])
    assert [i.id for i in kept] == ["2"]
    assert report.removed == 2 and report.by_term["liver"] == 2


def test_smoke_run_end_to_end(tmp_path):
    report = run(ROOT / "configs" / "smoke.yaml", tmp_path)
    assert report["suite"]["n_items"] == 12
    assert set(report["systems"]) == {"guesser", "always-b"}
    always_b = report["systems"]["always-b"]
    assert always_b["seeds"]["std"] == 0.0
    assert always_b["score"]["estimate"] == 4 / 12  # four smoke answers are B
    guesser = report["systems"]["guesser"]
    assert guesser["seeds"]["n_seeds"] == 3
    assert report["comparisons"][0]["baseline"] == "guesser"
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["suite"]["n_items"] == 12
    assert "Detectable difference" in (tmp_path / "report.md").read_text()


def test_smoke_run_with_filter(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text())
    cfg["exclude_topics"] = ["pneumonia", "tuberculosis"]
    cfg["exclude_topics_file"] = None
    cfg["suite"]["path"] = str(SMOKE)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    report = run(path, tmp_path / "out")
    assert report["suite"]["n_items"] == 10
    assert report["suite"]["filter"]["removed"] == 2


def test_cli_power(capsys):
    assert main(["power", "--n", "39", "--p", "0.8", "--target", "0.05"]) == 0
    out = capsys.readouterr().out
    assert "0.254" in out and "items per system" in out


def test_reasoning_style_parses_last_answer_line(tmp_path):
    from clinical_eval.suites.mcqa import MCQASuite, extract_final

    letters = list("ABCD")
    assert extract_final("A is tempting, but C fits.\nAnswer: C", letters) == "C"
    assert extract_final("**Answer:** (b)", letters) == "B"
    assert extract_final("Answer: A ... wait.\nAnswer: D", letters) == "D"
    assert extract_final("I pick B.", letters) is None
    path = tmp_path / "s.jsonl"
    path.write_text(
        '{"id": "1", "question": "Q?", "options": {"A": "x", "B": "y"}, "answer": "B"}\n'
    )
    suite = MCQASuite.from_jsonl("s", path, style="reasoning")
    assert "Answer: X" in suite.items[0].prompt
    assert suite.score(suite.items[0], "Option A is wrong.\nAnswer: B")[0] == 1.0
    assert suite.score(suite.items[0], "B")[0] == 0.0  # no Answer: line

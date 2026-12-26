"""Regression coverage for community submissions after the paper release."""

import json
from hashlib import sha256

import pytest

from analysis import corpus
from analysis.constants import REPO_ROOT, RIDDLES_PATH
from analysis.riddle_analysis.corpus_data import load_corpus


def test_paper_corpus_includes_unscored_riddles_and_matches_release():
    files = json.loads((REPO_ROOT / "data/manifests/canonical.json").read_text())["files"]
    counts = {entry["path"]: entry["rows"] for entry in files}
    frame = load_corpus()
    assert len(frame) == counts[RIDDLES_PATH.relative_to(REPO_ROOT).as_posix()]
    assert (~frame["is_benchmarked"]).any()
    assert frame["community"].nunique() == counts["data/canonical/corpus_metadata.csv"]


@pytest.mark.parametrize("change", ["append", "edit", "missing", "incomplete"])
def test_metadata_boundary(tmp_path, monkeypatch, change):
    path = tmp_path / "metadata.csv"
    header = ",".join(corpus.METADATA_COLUMNS) + "\n"
    row = "example,eng,English,Example,XXX,group,region,high,family,Latin,True,1\n"
    if change == "incomplete":
        row = row.replace("region", "")
    original = header + row
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "files": [
                    {"path": path.name, "rows": 1, "sha256": sha256(original.encode()).hexdigest()}
                ]
            }
        )
    )
    monkeypatch.setattr(corpus, "REPO_ROOT", tmp_path, raising=False)
    monkeypatch.setattr(corpus, "PAPER_MANIFEST", manifest, raising=False)
    monkeypatch.setattr(corpus, "CORPUS_METADATA_PATH", path)
    if change == "append":
        path.write_text(original + row.replace("example", "complete") + "pending,,,,,,,,,,,\n")
        assert corpus.load_corpus_metadata()["community"].tolist() == ["example"]
    elif change == "incomplete":
        path.write_text(original)
        with pytest.raises(ValueError, match="empty required"):
            corpus.load_corpus_metadata()
    else:
        path.write_text(header if change == "missing" else original.replace("region", "other"))
        with pytest.raises(ValueError, match="paper release"):
            corpus.load_corpus_metadata()

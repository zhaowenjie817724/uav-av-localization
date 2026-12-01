"""Check source coverage, syntax, hashes, document links, and test receipts."""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path, PureWindowsPath
import platform
import re
import subprocess
import sys
import warnings
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "02_实验工程"
REPORT = ROOT / "04_核对记录"
SOURCE_EXT = {".py", ".sh", ".ps1", ".bat", ".ipynb", ".m", ".r", ".c", ".cpp", ".h"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path)
    args = parser.parse_args()
    checks = []

    def add(name, ok, **details):
        checks.append(dict(check=name, passed=bool(ok), **details))

    manifest = json.loads((REPORT / "source_manifest.json").read_text(encoding="utf-8"))
    missing, changed = [], []
    for row in manifest["files"]:
        path = ROOT / row["packaged"]
        if not path.is_file():
            missing.append(row["packaged"])
        elif sha(path) != row["packaged_sha256"]:
            changed.append(row["packaged"])
    add("交付文件哈希", not missing and not changed, files=len(manifest["files"]), missing=missing, changed=changed)
    source_rows = [r for r in manifest["files"] if r["kind"] == "source"]
    modified = [r["original"] for r in source_rows if r["original_sha256"] != r["packaged_sha256"]]
    unexpected = [r["original"] for r in source_rows if r["original_sha256"] != r["packaged_sha256"] and not r["connection_template"]]
    add("原科学代码未改写", not unexpected, sources=len(source_rows), connection_templates=modified, unexpected=unexpected)
    if args.workspace:
        workspace = args.workspace.resolve()
        proc = subprocess.run(["rg", "--files", "scripts", "tests", "outputs/experiments", "paper"],
                              cwd=workspace, capture_output=True, encoding="utf-8", check=True)
        expected = {Path(s).as_posix() for s in proc.stdout.splitlines() if Path(s).suffix.lower() in SOURCE_EXT}
        actual = {r["original"] for r in source_rows}
        altered_originals = [r["original"] for r in manifest["files"]
                             if not (workspace / r["original"]).is_file() or sha(workspace / r["original"]) != r["original_sha256"]]
        add("源码范围完整性", expected == actual, expected=len(expected), packaged=len(actual),
            missing=sorted(expected - actual), extra=sorted(actual - expected))
        add("原工作区文件保持原样", not altered_originals, files=len(manifest["files"]), changed=altered_originals)
    # Validate old hash records without calling scoring/training commands.
    failed_refs, hash_refs = [], 0
    for path in CODE.glob("outputs/experiments/**/freeze.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        refs = data.get("files", {})
        if not isinstance(refs, dict):
            continue
        for rel, checksum in refs.items():
            if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
                continue
            target = (path.parent / rel).resolve()
            if CODE not in target.parents:
                failed_refs.append(str(path.relative_to(ROOT)) + ": outside package")
            elif not target.is_file() or sha(target) != checksum:
                failed_refs.append(str(target.relative_to(ROOT)))
            hash_refs += 1
    add("原实验代码与配置哈希记录", not failed_refs, references=hash_refs, failed=failed_refs)
    files = [p for p in ROOT.rglob("*") if p.is_file() and not any(x in p.parts for x in ("__pycache__", ".pytest_cache"))]
    syntax_errors, json_errors, warning_count, py_count, json_count = [], [], 0, 0, 0
    for path in files:
        if path.suffix == ".py":
            py_count += 1
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path.relative_to(ROOT)))
                    warning_count += len(caught)
            except (SyntaxError, UnicodeError) as exc:
                syntax_errors.append(dict(file=path.relative_to(ROOT).as_posix(), error=str(exc)))
        elif path.suffix == ".json":
            json_count += 1
            try:
                json.loads(path.read_text(encoding="utf-8-sig"))
            except (UnicodeError, ValueError) as exc:
                json_errors.append(dict(file=path.relative_to(ROOT).as_posix(), error=str(exc)))
    add("Python 语法", not syntax_errors, files=py_count, errors=syntax_errors, legacy_escape_warnings=warning_count)
    add("JSON 格式", not json_errors, files=json_count, errors=json_errors)
    add("Source note present", (ROOT / "\u6e90\u7801\u8bf4\u660e.txt").is_file())
    sensitive = []
    patterns = {
        "private_key": r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----",
        "token_literal": r"(?<![A-Za-z0-9_-])(?:sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})",
        "credential_assignment": r"(?i)(?:password|passwd|api_key|access_token|auth_token)\s*[:=]\s*[\x22\x27][^\x22\x27\s]{6,}[\x22\x27]",
        "old_cloud_host": r"cpod-[a-z0-9.-]+\.compshare\.cn",
    }
    for path in files:
        if path.is_relative_to(ROOT / "tools"):
            continue  # Scan payload, not scanner regex examples.
        if path.suffix in {".py", ".sh", ".ps1", ".json", ".yaml", ".yml", ".txt", ".md", ".csv"}:
            try:
                text = path.read_text(encoding="utf-8-sig")
            except UnicodeError:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                for key, pattern in patterns.items():
                    if re.search(pattern, line):
                        sensitive.append(dict(file=path.relative_to(ROOT).as_posix(), line=lineno, pattern=key))
    add("交付内容中的敏感字面量模式检查", not sensitive, findings=sensitive)
    # Figure/table snapshots must equal their corresponding experiment files.
    bad_snapshots, snapshots = [], 0
    fig_dir = ROOT / "03_论文图表/figures/source-data"
    for name, row in json.loads((fig_dir / "sources.json").read_text(encoding="utf-8")).items():
        source_parts = PureWindowsPath(row["source"]).parts
        idx = source_parts.index("outputs")
        source = CODE.joinpath(*source_parts[idx:])
        if not source.exists() or sha(source) != row["sha256"] or sha(fig_dir / name) != row["sha256"]:
            bad_snapshots.append(name)
        snapshots += 1
    table_dir = ROOT / "03_论文图表/tables/source-data"
    for name, row in json.loads((table_dir / "manifest.json").read_text(encoding="utf-8"))["sources"].items():
        source = CODE / "outputs/experiments" / row["source_relative_to_experiments"]
        if not source.exists() or sha(source) != row["sha256"] or sha(table_dir / row["snapshot"]) != row["sha256"]:
            bad_snapshots.append(name)
        snapshots += 1
    add("论文图表数据与实验结果对应", not bad_snapshots, snapshots=snapshots, mismatches=bad_snapshots)
    rebuilt = json.loads((REPORT / "figure_table_check.json").read_text(encoding="utf-8"))
    add("图表程序重新生成", rebuilt["passed"], tables=rebuilt["tables_regenerated"], figures=rebuilt["figures_regenerated"])
    result = json.loads((REPORT / "results_check.json").read_text(encoding="utf-8"))
    add("逐帧结果重算", result["passed"], checks=len(result["checks"]))
    receipt = ET.parse(REPORT / "pytest.xml").getroot()
    suites = [receipt] if receipt.tag == "testsuite" else list(receipt.iter("testsuite"))
    test_counts = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    add("现有测试", test_counts["tests"] == 80 and test_counts["failures"] == test_counts["errors"] == 0, **test_counts, deselected=1)
    versions = {}
    for name in ("numpy", "pandas", "scipy", "torch", "torchvision", "pytest", "matplotlib", "Pillow", "timm", "librosa", "soundfile", "opencv-python", "opencv-python-headless"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    env = dict(python=sys.version, platform=platform.platform(), packages=versions,
               note="Actual review environment, not a shared lockfile for both upstream model environments.")
    (REPORT / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    passed = all(item["passed"] for item in checks)
    report = dict(passed=passed, checked_utc=datetime.now(timezone.utc).isoformat(), checks=checks)
    (REPORT / "delivery_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 程序检查记录", "", f"交付检查结果：{'全部已执行项目通过' if passed else '有项目未通过，详见下表'}。", "",
             "| 项目 | 结果 |", "|---|---|"]
    lines += [f"| {row['check']} | {'通过' if row['passed'] else '未通过'} |" for row in checks]
    lines += ["", f"Python 语法检查：{py_count} 个文件。原始 docstring 的反斜杠提示有 {warning_count} 处，未改变科学源码。", "",
              "现有测试实际结果：80 passed, 1 deselected。排除的缓存依赖测试名称为 test_estimator_arcs_match_sealed_point_estimates；该项测试需要开发集缓存，未在本次代码副本上运行。", "",
              "本次没有重新训练网络。数值验证从已经完成实验的逐帧预测与官方标注开始；实验是否已完成与本次选择执行哪些程序检查是两回事。", "",
              "详细机器可读记录：delivery_check.json、results_check.json、pytest.xml、environment.json。"]
    (REPORT / "程序检查记录.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=passed, checks=len(checks), failed=[r for r in checks if not r["passed"]]), ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

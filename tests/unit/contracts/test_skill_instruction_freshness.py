"""Catch stale agent instructions and skill-tree inventory mistakes.

These checks target guidance an agent would follow today: recovery pins,
bundled-skill names, and pointers that escape a skill wheel. They do not
scan changelogs or other historical version mentions.
"""

from __future__ import annotations

import re
from pathlib import Path

from molcrys_kit.cli import main as cli_main


REPO_ROOT = Path(__file__).resolve().parents[3]
SKILLS_ROOT = REPO_ROOT / "skills"
CITATION_CFF = REPO_ROOT / "CITATION.cff"

_CITATION_VERSION_RE = re.compile(
    r"(?m)^version:\s*['\"]?([^\s'\"#]+)['\"]?\s*(?:#.*)?$"
)
_PIP_SPEC_RE = re.compile(
    r"""
    (?:python\s+-m\s+)?pip\s+install\s+
    (?P<flags>(?:--[a-zA-Z0-9-]+(?:\s+)?)*?)
    ["']molcrys-kit(?P<extra>\[[^\]]+\])?(?P<op>==|>=|~=|===)(?P<version>[^"'\s]+)["']
    """,
    re.VERBOSE,
)
_PIP_EXACT_UNQUOTED_RE = re.compile(
    r"(?:python\s+-m\s+)?pip\s+install\s+molcrys-kit(?P<extra>\[[^\]]+\])?==(?P<version>\S+)"
)
_MCK_COMMAND_RE = re.compile(r"\bmck\s+([a-z][a-z0-9-]*)\s+([a-z][a-z0-9-]*)")
_SKILL_NAME_RE = re.compile(
    r"""
    (?:bundled\s+)?(?:`)?(?P<name>[a-z][a-z0-9]+(?:-[a-z0-9]+)+)(?:`)?\s+skill
    |
    mck\s+skills\s+(?:show|tree)\s+(?P<cli>[a-z][a-z0-9-]+)
    """,
    re.VERBOSE | re.IGNORECASE,
)
_VIS_SKILL_RE = re.compile(
    r"\b(?:atomistic\s+)?visualization\s+skill\b",
    re.IGNORECASE,
)
_REPO_SCRIPT_RE = re.compile(
    r"""(?:python(?:3)?|py)\s+(?P<path>scripts/[^\s`'\"\\]+)"""
)

# Support pages may mention several commands; workflow leaves stay thin.
_SUPPORT_PAGES = {
    # Deliberately spans the common edits: it is what `mck quickref` prints.
    "references/quick-reference.md",
    "SKILL.md",
    "references/installation.md",
    "references/runtime.md",
    "references/reporting.md",
    "references/verification.md",
    "references/csd-environment.md",
    "references/query-and-filter.md",
    "references/export-and-handoff.md",
    "references/provenance-and-licensing.md",
}
_THIN_LEAF_ALLOWANCE = {
    "references/verification.md": 3,
}
_DEFAULT_MAX_MCK_COMMANDS = 2
_CURRENT_GUIDANCE = (
    SKILLS_ROOT,
    REPO_ROOT / "README.md",
    REPO_ROOT / "AGENTS.md",
    REPO_ROOT / "docs",
)
_SKIP_DOC_NAMES = {
    "changelog.md",
    "changelog.rst",
    "history.md",
    "news.md",
}


def _citation_version() -> str:
    text = CITATION_CFF.read_text(encoding="utf-8")
    match = _CITATION_VERSION_RE.search(text)
    assert match, "No top-level version field found in CITATION.cff"
    return match.group(1)


def _markdown_files() -> list[Path]:
    files = sorted(SKILLS_ROOT.glob("**/*.md"))
    files.extend([REPO_ROOT / "README.md", REPO_ROOT / "AGENTS.md"])
    files.extend(
        path
        for path in sorted((REPO_ROOT / "docs").glob("*.md"))
        if path.name.lower() not in _SKIP_DOC_NAMES
    )
    return [path for path in files if path.is_file()]


def _skill_markdown_files() -> list[Path]:
    return sorted(SKILLS_ROOT.glob("**/*.md"))


def _bundled_skill_names() -> set[str]:
    return {path.parent.name for path in SKILLS_ROOT.glob("*/SKILL.md")}


def _fenced_blocks(text: str, languages: set[str] | None = None) -> list[str]:
    blocks: list[str] = []
    pattern = re.compile(r"```([A-Za-z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
    for match in pattern.finditer(text):
        language = match.group(1).lower()
        if languages is None or language in languages:
            blocks.append(match.group(2))
    return blocks


def test_citation_version_is_present_and_pep440_like() -> None:
    version = _citation_version()
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:[a-zA-Z0-9.]*)?", version), version


def test_skill_runtime_recovery_uses_current_lower_bound() -> None:
    version = _citation_version()
    runtime_files = sorted(SKILLS_ROOT.glob("*/references/runtime.md"))
    assert runtime_files, "No skill runtime recovery pages found"
    expected = f'python -m pip install "molcrys-kit[desktop]>={version}"'
    for path in runtime_files:
        text = path.read_text(encoding="utf-8")
        assert expected in text, (
            f"{path} must recover with a current lower bound, not an exact "
            f"older pin; expected {expected}"
        )
        lowered = text.lower()
        assert "only if" in lowered or "only when" in lowered, (
            f"{path} must install or upgrade only when the package is missing "
            "or below the cited lower bound"
        )
        assert "optional extra" in lowered, (
            f"{path} must allow a targeted install when a missing optional "
            "extra caused the failure"
        )
        for match in _PIP_SPEC_RE.finditer(text):
            assert match.group("op") == ">=", (
                f"{path} recovery pin must use >= so a working newer install "
                f"is not downgraded: {match.group(0)}"
            )
            assert match.group("version") == version, (
                f"{path} recovery bound {match.group('version')} does not "
                f"match CITATION.cff {version}"
            )
            flags = match.group("flags") or ""
            assert "--upgrade" not in flags and "pip install --upgrade" not in text, (
                f"{path} must not tell agents to --upgrade on every recovery: "
                f"{match.group(0)}"
            )


def test_current_guidance_has_no_stale_molcrys_kit_pins() -> None:
    version = _citation_version()
    stale: list[str] = []
    for path in _markdown_files():
        text = path.read_text(encoding="utf-8")
        for match in list(_PIP_SPEC_RE.finditer(text)) + list(
            _PIP_EXACT_UNQUOTED_RE.finditer(text)
        ):
            op = match.groupdict().get("op", "==")
            pinned = match.group("version")
            if op == ">=" and pinned == version:
                continue
            if op in {"==", "===", "~="} or (op == ">=" and pinned != version):
                # A lower bound below the cited release, or an exact pin,
                # can downgrade or freeze an agent on stale packaging advice.
                stale.append(f"{path.relative_to(REPO_ROOT)}: {match.group(0)}")
    assert not stale, "Stale or conflicting molcrys-kit pins:\n" + "\n".join(stale)


def test_runtime_recovery_cannot_use_exact_equality_pin() -> None:
    for path in SKILLS_ROOT.glob("*/references/runtime.md"):
        text = path.read_text(encoding="utf-8")
        assert "molcrys-kit==" not in text, (
            f"{path} uses an exact pin that can downgrade a working install"
        )


def test_skill_pages_do_not_claim_missing_bundled_skills() -> None:
    bundled = _bundled_skill_names()
    unknown: list[str] = []
    visualization: list[str] = []
    for path in _skill_markdown_files():
        text = path.read_text(encoding="utf-8")
        relative = path.relative_to(REPO_ROOT)
        if _VIS_SKILL_RE.search(text) and "not a bundled skill" not in text.lower():
            visualization.append(str(relative))
        for match in _SKILL_NAME_RE.finditer(text):
            name = match.group("name") or match.group("cli")
            if name not in bundled:
                unknown.append(f"{relative}: {name}")
    assert not visualization, (
        "Skill pages claim a visualization skill that is not bundled: "
        + ", ".join(visualization)
    )
    assert not unknown, "Skill pages name unknown bundled skills:\n" + "\n".join(
        unknown
    )


def test_bundled_skills_do_not_point_at_repo_root_only_scripts() -> None:
    dangling: list[str] = []
    for skill_dir in sorted(path.parent for path in SKILLS_ROOT.glob("*/SKILL.md")):
        for markdown in skill_dir.glob("**/*.md"):
            text = markdown.read_text(encoding="utf-8")
            for match in _REPO_SCRIPT_RE.finditer(text):
                script_path = match.group("path")
                bundled = (skill_dir / script_path).resolve()
                if not bundled.is_file():
                    dangling.append(
                        f"{markdown.relative_to(REPO_ROOT)} -> {script_path}"
                    )
    assert not dangling, (
        "Bundled skills point at scripts that are not in the skill wheel:\n"
        + "\n".join(dangling)
    )


def test_fat_operation_leaves_were_split() -> None:
    forbidden = (
        SKILLS_ROOT / "operate-molecular-crystal" / "references" / "geometric-edits.md",
        SKILLS_ROOT / "operate-molecular-crystal" / "references" / "chemical-edits.md",
        SKILLS_ROOT / "analyze-molecular-crystal" / "references" / "cli-analyses.md",
    )
    present = [str(path.relative_to(REPO_ROOT)) for path in forbidden if path.exists()]
    assert not present, f"Fat skill leaves must stay split: {present}"


def test_workflow_leaves_document_few_cli_commands() -> None:
    over_wide: list[str] = []
    for markdown in _skill_markdown_files():
        skill_root = next(
            parent for parent in markdown.parents if parent.parent == SKILLS_ROOT
        )
        rel_inside_skill = markdown.relative_to(skill_root).as_posix()
        if rel_inside_skill in _SUPPORT_PAGES:
            continue
        text = markdown.read_text(encoding="utf-8")
        commands = {
            f"mck {group} {name}"
            for block in _fenced_blocks(text, {"bash", "sh", "shell"})
            for group, name in _MCK_COMMAND_RE.findall(block)
        }
        allowed = _THIN_LEAF_ALLOWANCE.get(rel_inside_skill, _DEFAULT_MAX_MCK_COMMANDS)
        if len(commands) > allowed:
            over_wide.append(f"{markdown.relative_to(REPO_ROOT)}: {sorted(commands)}")
    assert not over_wide, "Workflow leaves bundle too many CLI commands:\n" + "\n".join(
        over_wide
    )


def test_operate_workflow_leaves_link_verification() -> None:
    operate = SKILLS_ROOT / "operate-molecular-crystal"
    verification = (operate / "references" / "verification.md").resolve()
    missing: list[str] = []
    for markdown in sorted((operate / "references").glob("*.md")):
        if markdown.name in {"installation.md", "runtime.md", "verification.md"}:
            continue
        text = markdown.read_text(encoding="utf-8")
        linked = False
        for target in re.findall(r"\[[^]]+\]\(([^)]+)\)", text):
            if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target) or target.startswith("#"):
                continue
            resolved = (markdown.parent / target.split("#", 1)[0]).resolve()
            if resolved == verification:
                linked = True
        if not linked:
            missing.append(str(markdown.relative_to(REPO_ROOT)))
    assert not missing, "Operate leaves must link verification.md: " + ", ".join(
        missing
    )


def test_csd_exact_refcode_path_is_documented_on_the_entrypoint() -> None:
    text = (SKILLS_ROOT / "query-csd-structures" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert "scripts/demo_csd_disorder_workflow.py" in text
    assert "csd_database_version" in text
    assert "database version" in text.lower()
    assert "Do not read the query page first" in text
    assert "Provenance is still required" in text
    collapsed = " ".join(text.split())
    assert "Do not read the environment, query, or provenance pages first" not in collapsed
    export = (
        SKILLS_ROOT / "query-csd-structures" / "references" / "export-and-handoff.md"
    ).read_text(encoding="utf-8")
    assert "sanitize_forward_fixtures.py" not in export
    assert "mck operate disorder" not in export
    assert "mck io info" not in export
    assert "analyze-molecular-crystal" in export
    assert "operate-molecular-crystal" in export
    assert "provenance and licensing" in export.lower()


def test_operate_verification_distinguishes_product_types() -> None:
    text = (
        SKILLS_ROOT / "operate-molecular-crystal" / "references" / "verification.md"
    ).read_text(encoding="utf-8")
    assert "mck analyze sanity-check" in text
    assert "mck analyze cell-integrity" in text
    assert "last frame only" in text
    assert "every frame" in text
    assert "adjacent-frame" in text
    assert "read_extxyz" in text
    assert "mck validate-periodic-bundle" in text
    assert "n_failed" in text
    assert "passed" in text
    assert "zero" in text.lower() and "exit" in text.lower()
    assert "Do not invent an output file" in text or "do not invent an output file" in text
    interpolate = (
        SKILLS_ROOT / "operate-molecular-crystal" / "references" / "interpolate.md"
    ).read_text(encoding="utf-8")
    assert "verification.md" in interpolate
    assert "last-frame" in interpolate or "last frame" in interpolate


def test_inspect_route_documents_io_info_and_disorder_policy() -> None:
    found = False
    for path in SKILLS_ROOT.glob("*/references/inspect.md"):
        text = path.read_text(encoding="utf-8")
        assert "mck io info" in text
        assert "--resolve-disorder" in text
        assert "as_refined" in text
        assert "Total atoms" in text
        assert "Total sites (including disorder, unit cell)" in text
        assert "loaded structure" in text
        assert "Occupancy sum" in text
        assert "Total atoms (ordered unit cell)" in text
        assert "request, not proof of success" in text
        assert "ExtXYZ" in text and "POSCAR/CONTCAR" in text and "MRYX" in text
        assert "Disorder resolution: applied" in text
        assert "Total sites (selected replica)" in text
        assert "Partial-occupancy sites" in text
        assert "Source refined sites (unit cell)" in text
        assert "do not tell the user to re-run" in text
        found = True
    assert found, "Missing first-class inspect route for mck io info"


def test_required_cli_routes_are_linked_from_domain_routers() -> None:
    required = {
        "analyze-molecular-crystal": (
            "references/bond-orders.md",
            "references/cell-integrity.md",
            "references/polyhedron-network.md",
            "references/net-topology.md",
            "references/chemistry-notation.md",
            "references/inspect.md",
        ),
        "operate-molecular-crystal": (
            "references/transform-cell.md",
            "references/periodic-chains.md",
            "references/disorder-supercell.md",
            "references/interpolate.md",
            "references/forward-construction.md",
            "references/molecule-edits.md",
            "references/convert.md",
            "references/inspect.md",
        ),
    }
    for skill, leaves in required.items():
        router = (SKILLS_ROOT / skill / "SKILL.md").read_text(encoding="utf-8")
        for leaf in leaves:
            assert leaf in router, f"{skill} router must link {leaf}"
            assert (SKILLS_ROOT / skill / leaf).is_file(), leaf


def test_skills_cli_still_requires_name_or_all_for_tree() -> None:
    # Preserve the #240 contract: bare `tree` is a usage error, not a forest dump.
    from click.testing import CliRunner

    result = CliRunner().invoke(cli_main, ["skills", "tree"])
    assert result.exit_code == 2
    assert "SKILL_NAME or --all" in result.output

#!/usr/bin/env python3
"""Offline authoring helper for catalog batches. Runtime generation remains .NET-only."""
from __future__ import annotations
import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

TARGETS = {"characters": 500, "locations": 400, "motives": 400, "dynamics": 800}
ENTITY_COLLECTIONS = ("characters", "locations", "motives")


def load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: root JSON value must be an object")
    return value


def validate(catalog: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if catalog.get("schemaVersion") != 1:
        errors.append("schemaVersion must equal 1")

    worlds = catalog.get("worlds")
    dynamics = catalog.get("dynamics")
    if not isinstance(worlds, list) or not worlds:
        errors.append("worlds must be a non-empty array")
        return errors
    if not isinstance(dynamics, list) or not dynamics:
        errors.append("dynamics must be a non-empty array")
        return errors

    ids: set[str] = set()
    declared_subgenres: set[str] = set()

    def check_id(item: dict[str, Any], where: str) -> None:
        value = item.get("id")
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{where}: missing id")
        elif value.casefold() in ids:
            errors.append(f"duplicate id: {value}")
        else:
            ids.add(value.casefold())

    world_ids: set[str] = set()
    world_names: set[str] = set()
    for world in worlds:
        if not isinstance(world, dict):
            errors.append("worlds contains a non-object")
            continue
        check_id(world, "world")
        wid = world.get("id", "")
        world_ids.add(str(wid).casefold())
        world_name = world.get("name", "")
        if not isinstance(world_name, str) or not world_name.strip():
            errors.append(f"world {wid}: name is required")
        elif world_name.casefold() in world_names:
            errors.append(f"duplicate world name: {world_name}")
        else:
            world_names.add(world_name.casefold())
        language_guide = world.get("languageGuide")
        if not isinstance(language_guide, str) or not language_guide.strip():
            errors.append(f"world {wid}: languageGuide must be a non-empty string")
        subgenres = world.get("subgenres", [])
        if not isinstance(subgenres, list) or not subgenres:
            errors.append(f"world {wid}: subgenres must be a non-empty array")
            subgenres = []
        elif any(not isinstance(value, str) or not value.strip() for value in subgenres):
            errors.append(f"world {wid}: subgenres must contain non-empty strings")
        elif len({value.casefold() for value in subgenres}) != len(subgenres):
            errors.append(f"world {wid}: subgenres must be unique")
        declared_subgenres.update(value.casefold() for value in subgenres if isinstance(value, str))

        for collection in ENTITY_COLLECTIONS:
            records = world.get(collection, [])
            if not isinstance(records, list):
                errors.append(f"world {wid}: {collection} must be an array")
                continue
            minimum = 2 if collection == "characters" else 1
            if len(records) < minimum:
                errors.append(f"world {wid}: {collection} must contain at least {minimum} record(s)")
            names: set[str] = set()
            prompts: set[str] = set()
            for item in records:
                if not isinstance(item, dict):
                    errors.append(f"world {wid}: {collection} has a non-object record")
                    continue
                check_id(item, f"world {wid}.{collection}")
                name = item.get("name", "")
                prompt = item.get("promptText", "")
                subgenre = item.get("subgenre", "")
                if not isinstance(name, str) or not name.strip():
                    errors.append(f"{item.get('id')}: name is required")
                elif name.casefold() in names:
                    errors.append(f"world {wid}.{collection}: duplicate name {name!r}")
                else:
                    names.add(name.casefold())
                if not isinstance(prompt, str) or not prompt.strip():
                    errors.append(f"{item.get('id')}: promptText is required")
                elif prompt.casefold() in prompts:
                    errors.append(f"world {wid}.{collection}: duplicate promptText")
                else:
                    prompts.add(prompt.casefold())
                if subgenre not in subgenres:
                    errors.append(f"{item.get('id')}: undeclared subgenre {subgenre!r}")
                check_tag_fields(item, errors)

        world_tags = world.get("tags", [])
        if not isinstance(world_tags, list):
            errors.append(f"world {wid}: tags must be an array")
        else:
            for tag in world_tags:
                if not valid_tag(tag):
                    errors.append(f"world {wid}: invalid tag {tag!r}")

    crossover_bridge_requirements: list[tuple[str, set[str]]] = []
    crossover_texts: set[str] = set()
    dynamic_names: set[str] = set()
    dynamic_prompts: set[str] = set()
    has_single_world_dynamic = False
    has_crossover_dynamic = False
    for item in dynamics:
        if not isinstance(item, dict):
            errors.append("dynamics contains a non-object")
            continue
        check_id(item, "dynamics")
        name = item.get("name", "")
        prompt = item.get("promptText", "")
        if isinstance(name, str) and name.casefold() in dynamic_names:
            errors.append(f"dynamics: duplicate name {name!r}")
        elif isinstance(name, str):
            dynamic_names.add(name.casefold())
        if isinstance(prompt, str) and prompt.casefold() in dynamic_prompts:
            errors.append("dynamics: duplicate promptText")
        elif isinstance(prompt, str):
            dynamic_prompts.add(prompt.casefold())
        supports_single = item.get("supportsSingleWorld")
        supports_cross = item.get("supportsCrossover")
        if not isinstance(supports_single, bool) or not isinstance(supports_cross, bool):
            errors.append(f"{item.get('id')}: supportsSingleWorld and supportsCrossover must be booleans")
        has_single_world_dynamic = has_single_world_dynamic or supports_single is True
        has_crossover_dynamic = has_crossover_dynamic or supports_cross is True
        if supports_single is not True and supports_cross is not True:
            errors.append(f"{item.get('id')}: dynamic must support at least one generation mode")
        subgenre = item.get("subgenre")
        if not isinstance(subgenre, str) or not subgenre.strip():
            errors.append(f"{item.get('id')}: dynamic subgenre is required")
        elif subgenre.casefold() != "transversal" and subgenre.casefold() not in declared_subgenres:
            errors.append(f"{item.get('id')}: dynamic subgenre {subgenre!r} is not declared by any world")
        check_tag_fields(item, errors)
        if supports_cross is True:
            crossover_text = item.get("crossoverPromptText")
            if not isinstance(crossover_text, str) or not crossover_text.strip():
                errors.append(f"{item.get('id')}: crossoverPromptText is required")
            elif crossover_text.casefold() in crossover_texts:
                errors.append(f"{item.get('id')}: duplicate crossoverPromptText")
            else:
                crossover_texts.add(crossover_text.casefold())
            bridge_tags = [t for t in item.get("requiredTags", []) if isinstance(t, str) and t.startswith("bridge:")]
            if not bridge_tags:
                errors.append(f"{item.get('id')}: crossover dynamic must require bridge:* tag")
            crossover_bridge_requirements.append((str(item.get("id", "?")), set(bridge_tags)))

    if not has_single_world_dynamic:
        errors.append("at least one dynamic must support single-world generation")
    if not has_crossover_dynamic:
        errors.append("at least one dynamic must support crossover generation")
    if has_crossover_dynamic and len(worlds) < 2:
        errors.append("crossover generation requires at least two worlds")

    for world in worlds:
        if not isinstance(world, dict):
            continue
        wid = world.get("id", "?")
        locations = world.get("locations", [])
        for dynamic_id, bridge_tags in crossover_bridge_requirements:
            if not any(
                isinstance(loc, dict) and bridge_tags.issubset(set(loc.get("tags") or []))
                for loc in locations
            ):
                errors.append(
                    f"world {wid}: no single location provides all bridge tags "
                    f"required by crossover dynamic {dynamic_id}: {sorted(bridge_tags)}"
                )

    return errors


def valid_tag(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-z0-9][a-z0-9:_-]*", value) is not None


def check_tag_fields(item: dict[str, Any], errors: list[str]) -> None:
    normalized_fields: dict[str, list[Any]] = {}
    for field in ("tags", "requiredTags", "excludedTags"):
        if field not in item:
            errors.append(f"{item.get('id')}: required field {field} is missing")
        values = item.get(field, [])
        if not isinstance(values, list):
            errors.append(f"{item.get('id')}: {field} must be an array")
            normalized_fields[field] = []
            continue
        normalized_fields[field] = values
        seen: set[str] = set()
        for tag in values:
            if not valid_tag(tag):
                errors.append(f"{item.get('id')}: invalid {field} value {tag!r}")
            elif tag.casefold() in seen:
                errors.append(f"{item.get('id')}: duplicate {field} value {tag!r}")
            else:
                seen.add(tag.casefold())
    overlap = {t.casefold() for t in normalized_fields["requiredTags"] if isinstance(t, str)} & {
        t.casefold() for t in normalized_fields["excludedTags"] if isinstance(t, str)
    }
    if overlap:
        errors.append(f"{item.get('id')}: tags are both required and excluded: {sorted(overlap)}")


def counts(catalog: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"worlds": len(catalog.get("worlds", [])), "dynamics": len(catalog.get("dynamics", []))}
    for world in catalog.get("worlds", []):
        if not isinstance(world, dict):
            continue
        wid = world.get("id", "?")
        result[wid] = {name: len(world.get(name, [])) for name in ENTITY_COLLECTIONS}
    return result


def progress(catalog: dict[str, Any]) -> int:
    rows = []
    for world in catalog.get("worlds", []):
        if not isinstance(world, dict):
            continue
        wid = world.get("id", "?")
        rows.append((wid, len(world.get("characters", [])), len(world.get("locations", [])), len(world.get("motives", []))))
    print("World                         Characters       Locations          Motives")
    print("-" * 78)
    for wid, chars, locs, motives in rows:
        print(f"{wid:28} {chars:>5}/{TARGETS['characters']:<8} {locs:>5}/{TARGETS['locations']:<8} {motives:>5}/{TARGETS['motives']:<8}")
    dyn = len(catalog.get("dynamics", []))
    print(f"{'GLOBAL DYNAMICS':28} {dyn:>5}/{TARGETS['dynamics']}")
    return 0


def merge_catalog(base: dict[str, Any], addition: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(base))
    by_world = {world["id"]: world for world in result["worlds"]}
    for added_world in addition.get("worlds", []):
        wid = added_world.get("id")
        if wid not in by_world:
            raise ValueError(f"addition references unknown world {wid!r}; add the world explicitly first")
        target = by_world[wid]
        for collection in ENTITY_COLLECTIONS:
            target.setdefault(collection, []).extend(added_world.get(collection, []))
    result.setdefault("dynamics", []).extend(addition.get("dynamics", []))
    return result


def write_template(catalog: dict[str, Any], destination: Path) -> None:
    template = {
        "schemaVersion": catalog.get("schemaVersion", 1),
        "worlds": [
            {"id": world["id"], "characters": [], "locations": [], "motives": []}
            for world in catalog.get("worlds", [])
        ],
        "dynamics": []
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit, merge and track curated prompt catalog batches.")
    sub = parser.add_subparsers(dest="command", required=True)

    audit_parser = sub.add_parser("audit", help="Validate IDs, subgenres, tags and crossover bridges.")
    audit_parser.add_argument("catalog", type=Path)

    progress_parser = sub.add_parser("progress", help="Show catalog counts against recommended targets.")
    progress_parser.add_argument("catalog", type=Path)

    template_parser = sub.add_parser("template", help="Create an empty additions file for the current worlds.")
    template_parser.add_argument("catalog", type=Path)
    template_parser.add_argument("output", type=Path)

    merge_parser = sub.add_parser("merge", help="Merge a curated additions file after validation.")
    merge_parser.add_argument("catalog", type=Path)
    merge_parser.add_argument("additions", type=Path)
    merge_parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    try:
        catalog = load(args.catalog)
        if args.command == "audit":
            errors = validate(catalog)
            if errors:
                print("Catalog errors:")
                for error in errors:
                    print(f" - {error}")
                return 1
            print("Catalog structure and tag constraints are valid.")
            progress(catalog)
            return 0

        if args.command == "progress":
            progress(catalog)
            return 0

        if args.command == "template":
            write_template(catalog, args.output)
            print(f"Template written: {args.output}")
            return 0

        if args.command == "merge":
            additions = load(args.additions)
            merged = merge_catalog(catalog, additions)
            errors = validate(merged)
            if errors:
                print("Merge rejected; source catalog was not changed:")
                for error in errors:
                    print(f" - {error}")
                return 1
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Merged catalog written: {args.output}")
            progress(merged)
            return 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

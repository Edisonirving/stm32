import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


CATEGORIES = {
    "bird": {
        "category": "Category:Birds in flight",
        "queries": ["birds in flight sky", "bird flying silhouette", "bird in flight"],
        "seed_titles": [
            "File:Bird in flight.jpg",
            "File:Bird In Flight.jpg",
        ],
    },
    "helicopter": {
        "category": "Category:Helicopters in flight",
        "queries": ["helicopter flying sky", "helicopter silhouette", "helicopter in flight"],
        "seed_titles": [
            "File:Helicopter Silhouette.jpg",
        ],
    },
    "model_aircraft": {
        "category": "Category:Flying models of aircraft",
        "queries": ["radio controlled airplane sky", "model aircraft flying", "radio-controlled aircraft"],
        "seed_titles": [
            "File:Radio-controlled aircraft (1).jpg",
            "File:Radio-controlled aircraft, 09.jpg",
            "File:Radio-controlled aircraft, 06.jpg",
            "File:Radio-controlled aircraft, 62 and 9.jpg",
        ],
    },
    "paraglider": {
        "category": "Category:Paragliders",
        "queries": ["paraglider in sky", "paragliding silhouette", "paraglider"],
        "seed_titles": [
            "File:Paraglider.jpg",
            "File:ParaGlider.jpg",
            "File:The Paraglider. (15676235624).jpg",
            "File:Dune Soaring Paraglider.png",
            "File:Paraglider (14069641472).jpg",
            "File:Paraglider (31373313).jpg",
        ],
    },
    "utility_pole": {
        "category": "Category:Utility poles",
        "queries": ["utility pole sky", "power line pole silhouette", "power lines sky"],
        "seed_titles": [
            "File:Utility Pole.jpg",
            "File:Utility pole.jpg",
            "File:Electric pole.jpg",
            "File:Power line.jpg",
            "File:Power lines (2).jpg",
            "File:Power lines (3).jpg",
            "File:Power line (6973224489).jpg",
            "File:Електричен столб , Street electric pole.jpg",
        ],
    },
}

USER_AGENT = "Mozilla/5.0 (compatible; CodexAirNegativeCollector/1.0)"


def parse_args():
    parser = argparse.ArgumentParser(description="Download air-scene hard negatives from Wikimedia Commons.")
    parser.add_argument("--output", type=Path, default=Path("data/air_negatives_raw"))
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--timeout", type=int, default=30)
    return parser.parse_args()


def request_json(base_url: str, params: dict, timeout: int):
    query = urlencode(params)
    request = Request(f"{base_url}?{query}", headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def request_bytes(url: str, timeout: int):
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def list_category_members(category: str, limit: int, timeout: int):
    base_url = "https://commons.wikimedia.org/w/api.php"
    results = []
    cmcontinue = None
    while len(results) < limit:
        params = {
            "action": "query",
            "format": "json",
            "list": "categorymembers",
            "cmtitle": category,
            "cmtype": "file",
            "cmlimit": min(50, limit - len(results)),
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        payload = request_json(base_url, params, timeout=timeout)
        results.extend(payload.get("query", {}).get("categorymembers", []))
        cmcontinue = payload.get("continue", {}).get("cmcontinue")
        if not cmcontinue:
            break
        time.sleep(0.2)
    return results[:limit]


def search_file_members(search_query: str, limit: int, timeout: int):
    payload = request_json(
        "https://commons.wikimedia.org/w/api.php",
        {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": search_query,
            "gsrnamespace": 6,
            "gsrlimit": min(50, limit),
            "prop": "info",
        },
        timeout=timeout,
    )
    pages = payload.get("query", {}).get("pages", {})
    return [{"title": page.get("title")} for page in pages.values() if page.get("title")]


def resolve_image_url(title: str, timeout: int):
    payload = request_json(
        "https://commons.wikimedia.org/w/api.php",
        {
            "action": "query",
            "format": "json",
            "titles": title,
            "prop": "imageinfo",
            "iiprop": "url",
        },
        timeout=timeout,
    )
    pages = payload.get("query", {}).get("pages", {})
    for page in pages.values():
        imageinfo = page.get("imageinfo") or []
        if imageinfo:
            return imageinfo[0].get("url")
    return None


def main():
    args = parse_args()
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    split_dirs = {
        "train": output_root / "train",
        "valid": output_root / "valid",
        "test": output_root / "test",
    }
    for path in split_dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    summary = []
    for class_name, descriptor in CATEGORIES.items():
        class_dir = {split: split_dir / class_name for split, split_dir in split_dirs.items()}
        for path in class_dir.values():
            path.mkdir(parents=True, exist_ok=True)

        category = descriptor["category"]
        queries = descriptor["queries"]
        seed_titles = descriptor["seed_titles"]
        seen_titles = set()
        members = []
        for title in seed_titles:
            seen_titles.add(title)
            members.append({"title": title})
        for member in list_category_members(category=category, limit=args.per_class, timeout=args.timeout):
            title = member.get("title")
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)
            members.append(member)
        for query in queries:
            if len(members) >= args.per_class:
                break
            for member in search_file_members(search_query=query, limit=args.per_class, timeout=args.timeout):
                title = member.get("title")
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)
                members.append(member)
                if len(members) >= args.per_class:
                    break

        downloaded = 0
        for idx, member in enumerate(members):
            title = member.get("title")
            if not title:
                continue
            image_url = resolve_image_url(title=title, timeout=args.timeout)
            if not image_url:
                continue

            if idx < max(1, int(args.per_class * 0.7)):
                split = "train"
            elif idx < max(2, int(args.per_class * 0.9)):
                split = "valid"
            else:
                split = "test"

            suffix = Path(image_url).suffix or ".jpg"
            safe_stem = title.replace("File:", "").replace(" ", "_").replace("/", "_")
            target_path = class_dir[split] / f"{safe_stem}{suffix.lower()}"
            if target_path.exists():
                downloaded += 1
                continue
            try:
                image_bytes = request_bytes(image_url, timeout=args.timeout)
            except Exception:
                continue
            target_path.write_bytes(image_bytes)
            downloaded += 1
            time.sleep(0.2)

        summary.append(f"- {class_name}: downloaded {downloaded} files from {category} / search")

    print("Air negative download summary:")
    for line in summary:
        print(line)
    print(f"- output: {output_root}")


if __name__ == "__main__":
    main()

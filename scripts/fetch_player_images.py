
from pathlib import Path
from io import BytesIO
import unicodedata
import argparse
import json
import time
import re
import html
import sys

import requests
import pandas as pd

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.predict import CourtsidePredictor


ASSETS_PATH = ROOT / "assets" / "players"
CATALOG_PATH = ASSETS_PATH / "player_images.json"

WIKIDATA_API = "https://www.wikidata.org/w/api.php"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"

SESSION = requests.Session()

SESSION.headers.update({
    "User-Agent": (
        "COURTSIDE/2.0 "
        "(Academic project; "
        "https://github.com/Nayavvv/courtside)"
    )
})


def normalize_name(name):

    name = unicodedata.normalize("NFKD", name)

    name = "".join(
        char for char in name
        if not unicodedata.combining(char)
    )

    name = name.lower()

    return re.sub(r"[^a-z0-9]", "", name)


def clean_html(value):

    return html.unescape(
        re.sub(r"<[^>]+>", "", value or "")
    ).strip()


def request_json(url, params):

    time.sleep(0.5)

    response = SESSION.get(
        url,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def load_catalog():

    if CATALOG_PATH.exists():

        return json.loads(
            CATALOG_PATH.read_text(
                encoding="utf-8"
            )
        )

    return {}


def save_catalog(catalog):

    ASSETS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    CATALOG_PATH.write_text(
        json.dumps(
            catalog,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def find_wikidata_player(name, circuit):

    response = request_json(
        WIKIDATA_API,
        {
            "action": "wbsearchentities",
            "search": name,
            "language": "en",
            "format": "json",
            "type": "item",
            "limit": 8
        }
    )

    candidates = response.get("search", [])

    if not candidates:
        return None

    ids = "|".join(
        item["id"] for item in candidates
    )

    details = request_json(
        WIKIDATA_API,
        {
            "action": "wbgetentities",
            "ids": ids,
            "props": "claims|labels|aliases",
            "format": "json"
        }
    )

    property_id = (
        "P536" if circuit == "ATP"
        else "P597"
    )

    expected_name = normalize_name(name)

    matches = []

    for entity in details.get(
        "entities", {}
    ).values():

        claims = entity.get("claims", {})

        if property_id not in claims:
            continue

        if "P18" not in claims:
            continue

        names = [
            item["value"]
            for item in entity.get(
                "labels", {}
            ).values()
        ]

        for aliases in entity.get(
            "aliases", {}
        ).values():

            names.extend(
                item["value"]
                for item in aliases
            )

        normalized = {
            normalize_name(value)
            for value in names
        }

        if expected_name not in normalized:
            continue

        for statement in claims["P18"]:

            value = (
                statement["mainsnak"]
                .get("datavalue", {})
                .get("value")
            )

            if isinstance(value, str):

                matches.append({
                    "wikidata_id": entity["id"],
                    "filename": value
                })

                break

    # Evitar coincidencias ambiguas
    if len(matches) != 1:
        return None

    return matches[0]


def get_image_metadata(filename):

    response = request_json(
        COMMONS_API,
        {
            "action": "query",
            "titles": f"File:{filename}",
            "prop": "imageinfo",
            "iiprop": "url|extmetadata",
            "iiurlwidth": 480,
            "format": "json"
        }
    )

    pages = response.get(
        "query", {}
    ).get("pages", {})

    for page in pages.values():

        information = page.get("imageinfo", [])

        if not information:
            continue

        info = information[0]

        metadata = info.get(
            "extmetadata", {}
        )

        def value(key):

            return metadata.get(
                key, {}
            ).get("value", "")

        return {
            "url": info.get(
                "thumburl",
                info.get("url")
            ),
            "source": info.get(
                "descriptionurl", ""
            ),
            "author": clean_html(value("Artist")),
            "license": value("LicenseShortName"),
            "license_url": value("LicenseUrl"),
            "attribution": clean_html(
                value("Attribution")
            )
        }

    return None


def supported_license(license_name):

    license_name = license_name.upper().strip()

    return (
        license_name.startswith("CC BY ")
        or license_name.startswith("CC BY-SA ")
        or license_name == "CC0"
        or license_name == "PUBLIC DOMAIN"
    )


def download_image(url, destination):

    time.sleep(0.5)

    response = SESSION.get(
        url,
        timeout=30
    )

    response.raise_for_status()

    image = Image.open(
        BytesIO(response.content)
    )

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    image.thumbnail(
        (480, 600),
        Image.Resampling.LANCZOS
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    image.save(
        destination,
        format="JPEG",
        quality=90,
        optimize=True
    )


def fetch_players(circuit, limit=None):

    engine = CourtsidePredictor(circuit)

    players = engine.available_players()

    if limit is not None:

        players = players.head(limit)

    catalog = load_catalog()

    downloaded = 0
    cached = 0
    unavailable = 0
    errors = 0

    for i, player in enumerate(
        players.itertuples(index=False),
        start=1
    ):

        player_id = int(player.player_id)
        name = player.player_name

        key = f"{circuit}_{player_id}"

        destination = (
            ASSETS_PATH
            / circuit
            / f"{player_id}.jpg"
        )

        print(
            f"[{i}/{len(players)}] {name}",
            end=" | ",
            flush=True
        )

        if (
            destination.exists()
            and key in catalog
            and catalog[key].get("status") == "ok"
        ):

            cached += 1

            print("CACHE")

            continue

        try:

            entity = find_wikidata_player(
                name, circuit
            )

            if entity is None:

                unavailable += 1

                print("SIN COINCIDENCIA")

                continue

            metadata = get_image_metadata(
                entity["filename"]
            )

            if (
                not metadata
                or not supported_license(
                    metadata["license"]
                )
                or not metadata["url"]
                or not metadata["source"]
            ):

                unavailable += 1

                print("SIN LICENCIA COMPATIBLE")

                continue

            download_image(
                metadata["url"],
                destination
            )

            catalog[key] = {
                "status": "ok",
                "player_id": player_id,
                "player_name": name,
                "circuit": circuit,
                "path": str(
                    destination.relative_to(ROOT)
                ),
                **entity,
                **metadata,
                "modified": (
                    "Resized and converted to JPEG"
                )
            }

            save_catalog(catalog)

            downloaded += 1

            print("OK")

        except Exception as error:

            errors += 1

            print(
                f"ERROR: {error}"
            )

    print("\n" + "=" * 50)

    print("Circuito:", circuit)
    print("Jugadores consultados:", len(players))
    print("Fotografias descargadas:", downloaded)
    print("Fotografias en cache:", cached)
    print("No disponibles:", unavailable)
    print("Errores:", errors)

    print(
        "Cobertura:",
        f"{(downloaded + cached) / max(len(players), 1):.2%}"
    )

    print("=" * 50)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--circuit",
        choices=["ATP", "WTA", "ALL"],
        default="ALL"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    circuits = (
        ["ATP", "WTA"]
        if args.circuit == "ALL"
        else [args.circuit]
    )

    for circuit in circuits:

        fetch_players(
            circuit,
            limit=args.limit
        )

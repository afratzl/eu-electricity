#!/usr/bin/env python3
"""
Bluesky Bot - Annual (New Year) post
Posts the EU annual trend plot (2015 to last complete year, made by annual_trend_analysis.py) plus the
annual renewables and low-emission maps. Run manually once a year. Refuses to post a plot for the wrong year.
"""

import os
import sys
import json
import time
from datetime import datetime

import httpx
import requests
from atproto import Client, Request, models

START_YEAR = 2015


def expected_end_year():
    override = os.environ.get('ANNUAL_END_YEAR', '').strip()
    if override.isdigit():
        return int(override)
    today = datetime.now()
    return today.year - 1 if today.month == 1 else today.year


def download_file_from_google_drive(file_id, destination):
    r = requests.get("https://drive.google.com/uc?export=download", params={'id': file_id}, stream=True, timeout=60)
    r.raise_for_status()
    with open(destination, "wb") as f:
        for chunk in r.iter_content(32768):
            if chunk:
                f.write(chunk)
    return destination


def load_links():
    json_path = 'plots/drive_links.json'
    if not os.path.exists(json_path):
        print(f"❌ drive_links.json not found: {json_path}")
        return None
    with open(json_path, 'r') as f:
        return json.load(f)


def get_plot_from_drive(links, end_year):
    try:
        entry = links['EU']['AnnualPost']
    except KeyError:
        print("❌ No EU/AnnualPost plot in drive_links.json. Run the 'Annual Trend Plot' workflow first.")
        return None
    if entry.get('end_year') != end_year:
        print(f"❌ Stale plot: it ends in {entry.get('end_year')}, but the post needs {end_year}. "
              "Run the 'Annual Trend Plot' workflow, then run this again.")
        return None
    os.makedirs('plots', exist_ok=True)
    path = f'plots/EU_annual_trends_{START_YEAR}_{end_year}.png'
    print("📥 Downloading plot from Google Drive...")
    download_file_from_google_drive(entry['percentage']['file_id'], path)
    return path


def get_annual_map_from_drive(links, year, source, label):
    """Annual map of one source (made by the 'Generate Maps' workflow, period annual). Optional."""
    file_id = links.get('Maps', {}).get('Annual', {}).get(str(year), {}).get(source, {}).get('percentage', {}).get('file_id')
    if not file_id:
        print(f"⚠️  No {label} annual map found for {year} (run 'Generate Maps' with period annual and year {year})")
        return None
    path = f'plots/map_{source}_annual_{year}.png'
    print(f"📥 Downloading {label} map...")
    download_file_from_google_drive(file_id, path)
    return path


def format_percentage(value):
    """Right-align percentage to width 6, matching daily bot exactly"""
    return f"{value:>5.2f}%"


def create_post_text_and_facets(stats, year):
    """Same text layout as the monthly post, for the whole year, starting with a New Year greeting"""
    if True:
        date_str = f"{year}"

        wind_pct     = format_percentage(stats['wind'])
        hydro_pct    = format_percentage(stats['hydro'])
        solar_pct    = format_percentage(stats['solar'])
        nuclear_pct  = format_percentage(stats['nuclear'])
        gas_pct      = format_percentage(stats['gas'])
        coal_pct     = format_percentage(stats['coal'])
        ren_pct      = format_percentage(stats['renewables'])
        non_ren_pct  = format_percentage(stats['non_renewables'])
        # Low Emission = All Renewables + Nuclear - Biomass, same formula
        # and rationale as the daily bot (EU Taxonomy's 100 gCO2e/kWh
        # lifecycle threshold).
        low_emission_value = stats['renewables'] + stats['nuclear'] - stats['biomass']
        low_pct = format_percentage(low_emission_value)

        # Real, measured advance widths from Inter -- Bluesky's confirmed
        # default font. Same table as the daily bot, mirrored exactly here.
        # See bluesky_bot.py for the full derivation (measured directly
        # from InterVariable.ttf via fonttools, normalized to a 1000-unit
        # scale). Digits are NOT equal width in a proportional font --
        # '1' is noticeably narrower than most other digits -- so a fixed
        # space count drifts out of alignment depending on what values
        # happen to show up each month.
        CHAR_WIDTH = {
            '0': 631, '1': 407, '2': 610, '3': 618, '4': 646,
            '5': 593, '6': 620, '7': 566, '8': 619, '9': 620,
            '.': 288, '%': 982, ':': 288, ' ': 281,
        }
        CHAR_WIDTH.update({
            'i': 242, 'l': 242, 'r': 376,
            's': 528, 'a': 562, 'y': 562, 'c': 571,
            'e': 583, 'n': 591, 'u': 591, 'o': 600, 'd': 612,
            'S': 642, 'C': 731, 'H': 743, 'G': 746, 'N': 753, 'W': 985,
        })
        DEFAULT_WIDTH = 600  # fallback for any other character

        def visual_width(s):
            return sum(CHAR_WIDTH.get(ch, DEFAULT_WIDTH) for ch in s)

        col1_gap_width = 4 * 600 - 281  # roughly 4 average-width characters of breathing room, minus one space to save a character per line
        wind_col1 = f"Wind: {wind_pct}"
        hydro_col1 = f"Hydro: {hydro_pct}"
        solar_col1 = f"Solar: {solar_pct}"
        col1_target_width = max(visual_width(wind_col1), visual_width(hydro_col1), visual_width(solar_col1)) + col1_gap_width

        def pad_to_width(s, target_width):
            while visual_width(s) < target_width:
                s += ' '
            return s

        post_text = f"""Happy New Year!

In {date_str}, {ren_pct} of EU electricity generation was renewable, {low_pct} low-emission.

{pad_to_width(wind_col1, col1_target_width)}Nuclear: {nuclear_pct}
{pad_to_width(hydro_col1, col1_target_width)}Gas: {gas_pct}
{pad_to_width(solar_col1, col1_target_width)}Coal: {coal_pct}

eu-electricity.eu
#EU #Renewables #Electricity #EnergySky #ClimateSky"""

    # Build facets (clickable link + hashtags) -- identical to daily bot
    facets = []

    link_text  = "eu-electricity.eu"
    link_start = post_text.find(link_text)
    if link_start != -1:
        facets.append(
            models.AppBskyRichtextFacet.Main(
                features=[models.AppBskyRichtextFacet.Link(uri=f"https://{link_text}")],
                index=models.AppBskyRichtextFacet.ByteSlice(
                    byteStart=len(post_text[:link_start].encode('utf-8')),
                    byteEnd=len(post_text[:link_start + len(link_text)].encode('utf-8'))
                )
            )
        )

    for tag in ['#EU', '#Renewables', '#Electricity', '#EnergySky', '#ClimateSky']:
        tag_start = post_text.find(tag)
        if tag_start != -1:
            facets.append(
                models.AppBskyRichtextFacet.Main(
                    features=[models.AppBskyRichtextFacet.Tag(tag=tag[1:])],
                    index=models.AppBskyRichtextFacet.ByteSlice(
                        byteStart=len(post_text[:tag_start].encode('utf-8')),
                        byteEnd=len(post_text[:tag_start + len(tag)].encode('utf-8'))
                    )
                )
            )

    return post_text, facets


def post_to_bluesky():
    handle = os.environ.get('BLUESKY_HANDLE')
    password = os.environ.get('BLUESKY_PASSWORD')
    if not handle or not password:
        print("❌ Error: BLUESKY_HANDLE and BLUESKY_PASSWORD must be set")
        sys.exit(1)

    end_year = expected_end_year()
    links = load_links()
    if links is None:
        sys.exit(1)
    plot_path = get_plot_from_drive(links, end_year)
    if not plot_path:
        sys.exit(1)
    map_paths = [(p, a) for p, a in (
        (get_annual_map_from_drive(links, end_year, 'all-renewables', 'renewables'),
         f'Map of EU renewable electricity generation by country in {end_year}'),
        (get_annual_map_from_drive(links, end_year, 'all-low-emission', 'low emission'),
         f'Map of EU low-emission electricity generation (renewables plus nuclear, minus biomass) by country in {end_year}'),
    ) if p]

    stats = links['EU']['AnnualPost'].get('stats')
    if not stats:
        print("❌ No stats in EU/AnnualPost. Run the 'Annual Trend Plot' workflow again.")
        sys.exit(1)
    post_text, facets = create_post_text_and_facets(stats, end_year)
    print(f"\n📝 Post text:\n{post_text}\n")
    print(f"✓ Created {len(facets)} facets, {len(post_text)} characters")

    try:
        client = Client(base_url='https://eurosky.social', request=Request(timeout=httpx.Timeout(60.0, connect=15.0)))
        client.login(handle, password)
        print(f"✓ Logged in as {handle}")

        def upload_with_retry(path):
            data = open(path, 'rb').read()
            for attempt in range(4):
                try:
                    return client.upload_blob(data).blob
                except Exception as e:
                    if attempt == 3:
                        raise
                    wait = 10 * 2 ** attempt
                    print(f"  ⚠️  Upload attempt {attempt+1} failed ({type(e).__name__}: {e}), retrying in {wait}s...")
                    time.sleep(wait)

        images = [{'alt': f'Line chart of the share of each energy source in EU electricity generation, {START_YEAR} to {end_year}',
                   'image': upload_with_retry(plot_path)}]
        for p, alt in map_paths:
            try:
                images.append({'alt': alt, 'image': upload_with_retry(p)})
            except Exception as e:
                print(f"⚠️  Could not add a map, posting without it: {e}")

        client.send_post(
            text=post_text,
            facets=facets,
            embed={'$type': 'app.bsky.embed.images', 'images': images},
        )
        print("✓ Posted successfully!")
    except Exception as e:
        print(f"❌ Error posting to Bluesky: {type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    post_to_bluesky()

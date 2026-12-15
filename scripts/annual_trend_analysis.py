#!/usr/bin/env python3
"""
Annual Trend Plot for the New Year Bluesky post (manual run, once a year).

Draws the same chart as the website's Annual Trends / Relative Generation / All Sources plot for the EU,
but only for the years START_YEAR..END_YEAR (default END_YEAR = last complete year = current year - 1).
Nothing the website uses is touched: the plot goes to its own Drive folder (EU/AnnualPost/) and its link
to the 'AnnualPost' section of drive_links.json.
"""
import os
import sys
import json
import argparse
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import eu_energy_plotting as ep

START_YEAR = 2015


def make_plot(all_data, end_year, country_code='EU'):
    first = ep.ALL_SOURCES[0]
    totals = all_data.get('Total Generation')
    if not totals:
        print("❌ No Total Generation data")
        return None

    def annual(name):
        yd = all_data[name]['year_data']
        return {y: sum(yd[y].get(m, 0) for m in range(1, 13)) for y in yd if START_YEAR <= y <= end_year}

    total = annual('Total Generation')
    years = sorted(total)
    if not years or years[-1] != end_year:
        print(f"❌ Total Generation has no data for {end_year}")
        return None
    print(f"Years in plot: {years[0]} to {years[-1]}")

    series = {s: annual(s) if s in all_data else {} for s in ep.ALL_SOURCES}
    max_pct = 0
    for s, d in series.items():
        for y, v in d.items():
            if total.get(y, 0) > 0:
                max_pct = max(max_pct, v / total[y] * 100)
    max_pct *= 1.2

    fig, ax = plt.subplots(figsize=(12, 12))
    fig.patches.append(Rectangle((0, 0.86), 1.0, 0.14, transform=fig.transFigure,
                                 facecolor='#EBEBEB', edgecolor='none', zorder=0))
    plt.subplots_adjust(left=0.15, right=0.94, top=0.83, bottom=0.25)

    for s in ep.ALL_SOURCES:
        color = ep.ENTSOE_COLORS.get(s, 'black')
        d = series[s]
        yrs = sorted(set(d) & set(total))
        if yrs:
            pct = [d[y] / total[y] * 100 if total[y] > 0 else 0 for y in yrs]
            ax.plot(yrs, pct, marker='o', color=color, linewidth=6, markersize=13, label=ep._label(s))
        else:
            ax.plot(years, [0] * len(years), marker='o', color=color, linewidth=6, markersize=13,
                    label=s, alpha=0.3)

    ep.add_flag_and_labels(fig, country_code, 'Electricity Generation', 'Fraction of Total')
    ax.set_xlabel('Year', fontsize=24, fontweight='bold', labelpad=10)
    ax.set_ylabel('Electricity Generation (%)', fontsize=24, fontweight='bold', labelpad=10)
    ax.set_ylim(0, max_pct)
    ax.tick_params(axis='both', labelsize=22, length=8, pad=8)
    ax.grid(True, linestyle='--', alpha=0.7)

    empty = Rectangle((0, 0), 0, 0, fill=False, edgecolor='none', visible=False)
    h, l = ax.get_legend_handles_labels()
    order = [1, 2, 0, 3, 4, None, 5, 6, 7, 9, 8, None]
    ax.legend([h[i] if i is not None else empty for i in order],
              [l[i] if i is not None else '' for i in order],
              loc='upper left', bbox_to_anchor=(0.19, 0.165), bbox_transform=fig.transFigure,
              ncol=4, fontsize=18, frameon=False)

    os.makedirs('plots', exist_ok=True)
    path = f'plots/{country_code.lower()}_annual_post_{START_YEAR}_{end_year}.png'
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ Saved: {path}")
    return path


def annual_stats(all_data, end_year):
    """EU shares of total generation (%) in end_year, same keys as the monthly stats."""
    def ann(name):
        yd = all_data.get(name, {}).get('year_data', {}).get(end_year)
        return sum(yd.get(m, 0) for m in range(1, 13)) if yd else None
    total = ann('Total Generation')
    if not total:
        return None
    stats = {}
    for name, key in [('Wind', 'wind'), ('Hydro', 'hydro'), ('Solar', 'solar'), ('Nuclear', 'nuclear'),
                      ('Gas', 'gas'), ('Coal', 'coal'), ('Biomass', 'biomass'), ('All Renewables', 'renewables')]:
        v = ann(name)
        if v is None:
            print(f"❌ No {end_year} data for {name}")
            return None
        stats[key] = round(v / total * 100, 2)
    stats['non_renewables'] = round(100 - stats['renewables'], 2)   # Total minus All Renewables
    print(f"Stats {end_year}: {stats}")
    return stats


def save_links(country_code, end_year, result, stats):
    f = 'plots/drive_links.json'
    links = {}
    if os.path.exists(f):
        try:
            links = json.load(open(f))
        except Exception:
            pass
    links.setdefault(country_code, {})['AnnualPost'] = {
        'end_year': end_year, 'start_year': START_YEAR, 'percentage': result, 'stats': stats}
    json.dump(links, open(f, 'w'), indent=2)
    print(f"  ✓ drive_links.json updated for {country_code} / AnnualPost")


def main():
    ap = argparse.ArgumentParser(description='Annual trend plot for the New Year post')
    ap.add_argument('--end-year', type=int, default=None, help='Last year in the plot (default: current year - 1)')
    args = ap.parse_args()
    end_year = args.end_year or datetime.now().year - 1

    if not os.environ.get('GOOGLE_CREDENTIALS_JSON'):
        print("⚠ GOOGLE_CREDENTIALS_JSON not set")
        sys.exit(1)

    print(f"ANNUAL POST PLOT: EU, {START_YEAR} to {end_year}")
    loaded = ep.load_data_from_google_sheets(country_code='EU')
    all_data = loaded[0] if isinstance(loaded, tuple) else loaded
    if not all_data:
        print("❌ Could not load EU data")
        sys.exit(1)

    path = make_plot(all_data, end_year)
    if not path:
        sys.exit(1)

    stats = annual_stats(all_data, end_year)
    if not stats:
        sys.exit(1)

    drive = ep.initialize_drive_service()
    result = ep.upload_plot_to_drive(drive, path, plot_type='AnnualPost', country='EU') if drive else None
    if not result:
        print("❌ Drive upload failed")
        sys.exit(1)
    save_links('EU', end_year, result, stats)


if __name__ == "__main__":
    main()

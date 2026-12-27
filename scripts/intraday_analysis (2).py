#!/usr/bin/env python3
"""
Unified Intraday Energy Analysis Script - REFACTORED
Architecture:
  Phase 1: Data Collection - Fetch all atomic sources + aggregates
  Phase 2: Projection & Correction - Apply component-level corrections
  Phase 3: Plot Generation - Create visualizations from corrected data
  Phase 4: Summary Table Update - Update Google Sheets with yesterday/last week data

Key improvements:
- Weekly hourly averages for projection (not daily)
- Component-level aggregate correctionSi=so
- Proper Total Generation correction using all sources
- Debug output for threshold violations
- Google Sheets integration for summary table
"""

from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError
import entsoe.entsoe
import entsoe.parsers

# CRITICAL: Set new API endpoint (ENTSO-E migration November 2024)
# See: https://github.com/EnergieID/entsoe-py/issues/154
entsoe.entsoe.URL = 'https://external-api.tp.entsoe.eu/api'

# Custom parser to handle new XML format from ENTSO-E API
def _parse_load_timeseries(soup):
    """
    Custom parser for ENTSO-E API load timeseries
    Handles the new XML format after November 2024 API migration
    """
    import pandas as pd
    
    positions = []
    prices = []
    for point in soup.find_all('point'):
        positions.append(int(point.find('position').text))
        prices.append(float(point.find('quantity').text))

    series = pd.Series(index=positions, data=prices)
    series = series.sort_index()

    series.index = [v for i, v in enumerate(entsoe.parsers._parse_datetimeindex(soup)) if i+1 in series.index]

    return series

# Monkey-patch the parser into entsoe module
entsoe.parsers._parse_load_timeseries = _parse_load_timeseries

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime, timedelta
import calendar
import warnings
import threading
import os
import sys
import argparse
import time
import json
import random
from matplotlib.patches import Rectangle

# Google Drive imports (for plot hosting)
try:
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload
    from googleapiclient.errors import HttpError
    from google.oauth2.service_account import Credentials as ServiceAccountCredentials
    GDRIVE_AVAILABLE = True
except ImportError:
    GDRIVE_AVAILABLE = False
    print("⚠ Google Drive API not available - plots will not be uploaded to Drive")

warnings.filterwarnings('ignore')

# Force unbuffered output for real-time progress display
import functools
print = functools.partial(print, flush=True)

# Google Sheets imports (lazy loaded to avoid errors if not installed)
try:
    import gspread
    from gspread.http_client import HTTPClient as _GspreadHTTPClient
    import requests as _requests
    from google.oauth2.service_account import Credentials
    GSPREAD_AVAILABLE = True
except ImportError:
    GSPREAD_AVAILABLE = False
    print("⚠ gspread not available - Google Sheets update will be skipped")

# Create plots directory
os.makedirs('plots', exist_ok=True)

# Today's lines stop this many minutes before the time of the run (the newest ENTSO-E values are often
# incomplete: some countries report later than others)
TODAY_CUTOFF_MINUTES = 30

# Atomic sources (cannot be broken down further)
ATOMIC_SOURCES = ['solar', 'wind', 'hydro', 'biomass', 'geothermal', 
                  'gas', 'coal', 'nuclear', 'oil', 'waste']

# Aggregate sources
AGGREGATE_SOURCES = ['all-renewables', 'all-non-renewables']

# Aggregate definitions
AGGREGATE_DEFINITIONS = {
    'all-renewables': ['solar', 'wind', 'hydro', 'biomass', 'geothermal'],
    'all-non-renewables': ['gas', 'coal', 'nuclear', 'oil', 'waste']
}

# Energy source keyword mapping
from config import EU_COUNTRIES, NON_EU_COUNTRIES, ENTSOE_COUNTRIES, SOURCE_KEYWORDS, DISPLAY_NAMES, ENTSOE_COLORS, COUNTRY_DISPLAY_NAMES
from config import DERIVED_SOURCES, DERIVED_DISPLAY_NAMES, DERIVED_SHEET_NAMES
from ned_client import fetch_ned_generation

# Derived series (Total, Low Emission, High Emission) need display names
# here for plot titles. Overlaid locally on purpose: config's DISPLAY_NAMES
# also drives which maps get generated, and the maps script cannot compute
# these yet.
DISPLAY_NAMES = {**DISPLAY_NAMES, **DERIVED_DISPLAY_NAMES}

def format_change_percentage(value):
    """
    Format change percentage with smart decimal handling
    - If |value| >= 10: No decimals (e.g., "+180%", "-58%")
    - If |value| < 10: One decimal (e.g., "+5.8%", "+0.3%", "-2.1%")
    """
    if abs(value) >= 10:
        return f"{value:+.0f}%"  # + sign for positive, - for negative
    else:
        return f"{value:+.1f}%"


# ENTSO-E answers received during this run, keyed by the request. A request has no source in it: it
# returns every generation type for one country and window. The collection loop, however, asks for
# the same country and window once per source pass (13 times, with 5 windows per country), only to
# keep a different column each time. Remembering each answer means ENTSO-E is asked once and every
# pass picks its own columns out of the saved table. Only final answers are kept (data, or "ENTSO-E
# has no data for this"). A failed request is never kept, so a passing hiccup is retried by the next
# pass exactly as before instead of leaving every pass without data.
# Every caller receives its own independent copy of the saved table, so what one pass does to its
# table can never reach another pass (exactly as when every pass downloaded its own).
_ENTSOE_CACHE = {}
_ENTSOE_STATS = {'requests': 0, 'from_memory': 0}


def get_intraday_data_for_country(country, start_date, end_date, client, data_type='generation', max_retries=3, extra_hour=True):
    """
    Get intraday data for a specific country and date range with retry logic

    NL generation data comes from ned.nl instead of ENTSO-E, since ENTSO-E
    massively underreports NL solar and onshore wind. See ned_client.py for
    the full mapping and rationale. This only applies to generation data --
    NL load data (not currently used anywhere in this file) still goes
    through the normal ENTSO-E path below.

    ned.nl's own exclusive-end date boundary (validfrom[strictly_before])
    already does what ENTSO-E's extra_hour=True hack works around, so the
    extra_hour parameter is intentionally ignored for the NL/ned.nl branch.
    """
    if country == 'NL' and data_type == 'generation':
        start_str = pd.Timestamp(start_date).strftime('%Y-%m-%d')
        end_str = pd.Timestamp(end_date).strftime('%Y-%m-%d')

        try:
            data = fetch_ned_generation(start_str, end_str)
        except Exception as e:
            print(f"    ✗ ned.nl fetch failed for NL ({start_str} to {end_str}): {e}")
            return pd.DataFrame()

        # fetch_ned_generation already returns Europe/Brussels-indexed data,
        # so no timezone conversion is needed here (unlike the ENTSO-E path
        # below, which does its own tz handling).
        return data

    start = pd.Timestamp(start_date, tz='Europe/Brussels')
    end = pd.Timestamp(end_date, tz='Europe/Brussels')
    if extra_hour:
        end = end + timedelta(hours=1)

    cache_key = (country, start, end, data_type)   # start and end already include the extra hour
    if cache_key in _ENTSOE_CACHE:
        _ENTSOE_STATS['from_memory'] += 1
        return _ENTSOE_CACHE[cache_key].copy()

    for attempt in range(max_retries):
        try:
            if data_type == 'generation':
                _ENTSOE_STATS['requests'] += 1
                data = client.query_generation(country, start=start, end=end)
            elif data_type == 'load':
                _ENTSOE_STATS['requests'] += 1
                data = client.query_load(country, start=start, end=end)
            else:
                return pd.DataFrame()

            if data.empty:
                _ENTSOE_CACHE[cache_key] = pd.DataFrame()
                return pd.DataFrame()

            # Convert to Brussels timezone
            if data.index.tz is None:
                data.index = data.index.tz_localize('UTC').tz_convert('Europe/Brussels')
            elif str(data.index.tz) != 'Europe/Brussels':
                data.index = data.index.tz_convert('Europe/Brussels')

            time.sleep(0.1)
            _ENTSOE_CACHE[cache_key] = data.copy()
            return data

        except NoMatchingDataError:
            # ENTSO-E has no data for this country and window. That answer does not change within a
            # run, so keep it and stop asking (before, every pass retried it 3 times).
            _ENTSOE_CACHE[cache_key] = pd.DataFrame()
            return pd.DataFrame()

        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 0.1
                time.sleep(wait_time)
            else:
                time.sleep(0.1)
                return pd.DataFrame()

    return pd.DataFrame()


def extract_source_from_generation_data(generation_data, source_keywords):
    """
    Extract energy source data
    """
    relevant_columns = []
    for keyword in source_keywords:
        matching_cols = [
            col for col in generation_data.columns
            if keyword in col
            and not (isinstance(col, tuple) and 'Actual Consumption' in col)
        ]
        relevant_columns.extend(matching_cols)
    relevant_columns = list(set(relevant_columns))

    if relevant_columns:
        if len(relevant_columns) == 1:
            energy_series = generation_data[relevant_columns[0]]
        else:
            # min_count=1: a timestamp that is missing in ALL of the source's columns stays missing (NaN)
            # instead of becoming 0.0. A plain sum() turns "no data" into a zero, and the projection only
            # fills in values that are missing, never zeros. Without this, a source made of several columns
            # (coal, gas, wind, hydro) was never projected while a one-column source (solar) was.
            energy_series = generation_data[relevant_columns].sum(axis=1, min_count=1)
        return energy_series, relevant_columns
    else:
        return pd.Series(0, index=generation_data.index), []


def floor_to_15min(ts):
    """Round a timestamp down to the previous 15 minute mark.

    Done in UTC on purpose. Calling .floor() or .ceil() directly on a Brussels timestamp raises
    AmbiguousTimeError for anything in the repeated 02:00-03:00 hour when the clocks go back (last
    Sunday of October), and NonExistentTimeError when a result lands in the hour that is skipped
    when they go forward (last Sunday of March). 15 minute marks are the same in UTC and Brussels
    (the offset is a whole number of hours), and UTC has neither problem."""
    if ts.tzinfo is None:
        return ts.floor('15min')
    return ts.tz_convert('UTC').floor('15min').tz_convert(ts.tzinfo)


def ceil_to_15min(ts):
    """Round a timestamp up to the next 15 minute mark (in UTC, see floor_to_15min)."""
    if ts.tzinfo is None:
        return ts.ceil('15min')
    return ts.tz_convert('UTC').ceil('15min').tz_convert(ts.tzinfo)


def interpolate_country_data(country_series, country_name, mark_extrapolated=False):
    """
    Interpolate to 15-minute resolution
    """
    if len(country_series) == 0:
        return None

    time_diffs = country_series.index.to_series().diff().dt.total_seconds() / 60
    most_common_interval = time_diffs.mode().iloc[0] if not time_diffs.mode().empty else 15

    start_time = floor_to_15min(country_series.index.min())
    end_time = ceil_to_15min(country_series.index.max())
    complete_index = pd.date_range(start_time, end_time, freq='15min')
  
    last_actual_time = country_series.dropna().index.max() if mark_extrapolated else None

    if most_common_interval >= 45:  # Hourly
        interpolated = country_series.reindex(complete_index)
        
        # Try cubic interpolation, fall back to linear if not enough points
        try:
            interpolated = interpolated.interpolate(method='cubic', limit_area='inside')
        except ValueError as e:
            # Cubic needs at least 4 points; fall back to linear for sparse data
            if "derivatives at boundaries" in str(e):
                interpolated = interpolated.interpolate(method='linear', limit_area='inside')
            else:
                raise

        if mark_extrapolated:
            mask = complete_index > last_actual_time
            interpolated.loc[mask] = np.nan
    else:  # Already 15-min
        interpolated = country_series.reindex(complete_index)
        interpolated = interpolated.interpolate(method='linear', limit_area='inside')

        if mark_extrapolated:
            mask = complete_index > last_actual_time
            interpolated.loc[mask] = np.nan

    return interpolated


def aggregate_eu_data(countries, start_date, end_date, client, source_keywords, data_type='generation', mark_extrapolated=False, extra_hour=True):
    """
    Aggregate energy data across EU countries
    Returns: (eu_total, country_data_df, successful_countries)
    """
    all_interpolated_data = []
    successful_countries = []

    for country in countries:
        country_data = get_intraday_data_for_country(country, start_date, end_date, client, data_type, extra_hour=extra_hour)

        if not country_data.empty:
            if data_type == 'generation':
                country_energy, energy_columns = extract_source_from_generation_data(country_data, source_keywords)

                if energy_columns:
                    country_energy.name = country
                    interpolated = interpolate_country_data(country_energy, country, mark_extrapolated=mark_extrapolated)

                    if interpolated is not None:
                        all_interpolated_data.append(interpolated)
                        successful_countries.append(country)

    if not all_interpolated_data:
        return pd.Series(dtype=float), pd.DataFrame(), []

    combined_df = pd.concat(all_interpolated_data, axis=1)
    eu_total = combined_df.sum(axis=1, skipna=True)

    return eu_total, combined_df, successful_countries


# ============================================================================
# PHASE 1: DATA COLLECTION
# ============================================================================

def collect_all_data(api_key):
    """
    Phase 1: Collect ALL data for all atomic sources, aggregates, and total generation
    Returns a structured data object with everything we need
    """
    client = EntsoePandasClient(api_key=api_key)
    
    print("=" * 80)
    print("PHASE 1: DATA COLLECTION")
    print("=" * 80)
    
    # Cache fetch time at start for consistent cutoff across all sources
    fetch_time = pd.Timestamp.now(tz='Europe/Brussels')
    print(f"🕐 Reference fetch time: {fetch_time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    
    # Define periods
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday = today - timedelta(days=1)
    week_ago_end = yesterday
    week_ago_start = week_ago_end - timedelta(days=7)
    year_ago_end = datetime(today.year - 1, yesterday.month, yesterday.day)
    year_ago_start = year_ago_end - timedelta(days=7)
    two_years_ago_end = datetime(today.year - 2, yesterday.month, yesterday.day)
    two_years_ago_start = two_years_ago_end - timedelta(days=7)
    
    periods = {
        'today': (today, today + timedelta(days=1)),
        'yesterday': (yesterday, yesterday + timedelta(days=1)),
        'week_ago': (week_ago_start, week_ago_end),
        'year_ago': (year_ago_start, year_ago_end),
        'two_years_ago': (two_years_ago_start, two_years_ago_end)
    }
    
    # Data storage
    data_matrix = {
        'atomic_sources': {},  # source -> period -> country_df
        'aggregates': {},      # source -> period -> eu_total_series
        'total_generation': {} # period -> country_df
    }
    
    # Fetch atomic sources (with country breakdown)
    print("\n📊 Fetching 10 Atomic Sources (with country data)...")
    for source in ATOMIC_SOURCES:
        print(f"\n  {DISPLAY_NAMES[source]}:")
        data_matrix['atomic_sources'][source] = {}
        
        for period_name, (start_date, end_date) in periods.items():
            mark_extrap = (period_name in ['today', 'yesterday'])
            # Always extend the query by 1 hour -- this correctly captures
            # each period's 23:00-24:00 slot for its last day (ENTSO-E's
            # exclusive-end boundary would otherwise clip it). Previously
            # this was only done for today/yesterday, causing week_ago/
            # year_ago/two_years_ago to silently average their 23:00-24:00
            # slot across only 6 days instead of 7 for that one hour.
            extra_hour = True
            
            eu_total, country_df, countries = aggregate_eu_data(
                EU_COUNTRIES, start_date, end_date, client,
                SOURCE_KEYWORDS[source], 'generation', mark_extrapolated=mark_extrap, extra_hour=extra_hour
            )
            
            _, non_eu_df, non_eu_countries = aggregate_eu_data(
                NON_EU_COUNTRIES, start_date, end_date, client,
                SOURCE_KEYWORDS[source], 'generation', mark_extrapolated=mark_extrap, extra_hour=extra_hour
            )
            if not non_eu_df.empty:
                country_df = pd.concat([country_df, non_eu_df], axis=1)
            
            # Trim any spillover past the period's own intended end_date --
            # extending the query by 1 hour above also pulls in the first
            # timestamp of the NEXT day (an accidental 8th day), which this
            # removes while keeping the correctly-captured last hour.
            if not country_df.empty:
                country_df = country_df[country_df.index < pd.Timestamp(end_date, tz='Europe/Brussels')]
            
            if not country_df.empty:
                data_matrix['atomic_sources'][source][period_name] = country_df
                print(f"    {period_name}: ✓ {len(countries) + len(non_eu_countries)} countries, {len(country_df)} timestamps")
            else:
                print(f"    {period_name}: ✗ No data")
    
    # Fetch All Renewables per country, like the atomic sources (EU members plus non-EU countries).
    # It includes categories that none of the tracked sources covers (Other renewable, Marine).
    # All Non-Renewables is derived below from the total, like the monthly data does.
    print("\n📊 Fetching All Renewables (with country data)...")
    print(f"\n  {DISPLAY_NAMES['all-renewables']}:")
    data_matrix['aggregates']['all-renewables'] = {}
    
    for period_name, (start_date, end_date) in periods.items():
        mark_extrap = (period_name in ['today', 'yesterday'])
        extra_hour = True
        
        _, country_df, countries = aggregate_eu_data(
            EU_COUNTRIES, start_date, end_date, client,
            SOURCE_KEYWORDS['all-renewables'], 'generation', mark_extrapolated=mark_extrap, extra_hour=extra_hour
        )
        _, non_eu_df, non_eu_countries = aggregate_eu_data(
            NON_EU_COUNTRIES, start_date, end_date, client,
            SOURCE_KEYWORDS['all-renewables'], 'generation', mark_extrapolated=mark_extrap, extra_hour=extra_hour
        )
        if not non_eu_df.empty:
            country_df = pd.concat([country_df, non_eu_df], axis=1)
        
        if not country_df.empty:
            country_df = country_df[country_df.index < pd.Timestamp(end_date, tz='Europe/Brussels')]
        
        if not country_df.empty:
            data_matrix['aggregates']['all-renewables'][period_name] = country_df
            print(f"    {period_name}: ✓ {len(countries) + len(non_eu_countries)} countries, {len(country_df)} timestamps")
        else:
            print(f"    {period_name}: ✗ No data")
    
    # Every category (the keywords of both aggregates together): used for the total generation below
    all_gen_keywords = SOURCE_KEYWORDS['all-renewables'] + SOURCE_KEYWORDS['all-non-renewables']
    
    # Fetch Total Generation (with country breakdown for denominator correction)
    print("\n📊 Fetching Total Generation (with country data)...")
    for period_name, (start_date, end_date) in periods.items():
        mark_extrap = (period_name in ['today', 'yesterday'])
        # Same fix as above -- always capture the last hour, then trim
        # any accidental 8th-day spillover.
        extra_hour = True
        
        eu_total, country_df, countries = aggregate_eu_data(
            EU_COUNTRIES, start_date, end_date, client,
            all_gen_keywords, 'generation', mark_extrapolated=mark_extrap, extra_hour=extra_hour
        )
        
        _, non_eu_df, non_eu_countries = aggregate_eu_data(
            NON_EU_COUNTRIES, start_date, end_date, client,
            all_gen_keywords, 'generation', mark_extrapolated=mark_extrap, extra_hour=extra_hour
        )
        if not non_eu_df.empty:
            country_df = pd.concat([country_df, non_eu_df], axis=1)
        
        if not country_df.empty:
            country_df = country_df[country_df.index < pd.Timestamp(end_date, tz='Europe/Brussels')]
        
        if not country_df.empty:
            data_matrix['total_generation'][period_name] = country_df
            print(f"  {period_name}: ✓ {len(countries) + len(non_eu_countries)} countries, {len(country_df)} timestamps")
        else:
            print(f"  {period_name}: ✗ No data")
    
    # All Non-Renewables = Total Generation - All Renewables, per country: the same definition the monthly data
    # uses. (Summing the non-renewable keywords instead would count Other renewable twice, because the keyword
    # "Other" also matches the column "Other renewable".)
    data_matrix['aggregates']['all-non-renewables'] = {}
    for period_name, total_df in data_matrix['total_generation'].items():
        renewables_df = data_matrix['aggregates'].get('all-renewables', {}).get(period_name)
        if renewables_df is None:
            continue
        countries_with_both = [c for c in total_df.columns if c in renewables_df.columns]
        if not countries_with_both:
            continue
        non_renewables_df = (total_df[countries_with_both] - renewables_df[countries_with_both].reindex(total_df.index)).clip(lower=0)
        data_matrix['aggregates']['all-non-renewables'][period_name] = non_renewables_df
    
    print("\n✓ Data collection complete!")
    print(f"   ENTSO-E requests this run: {_ENTSOE_STATS['requests']} "
          f"({_ENTSOE_STATS['from_memory']} further answers served from memory)")
    return data_matrix, periods, fetch_time


def missing_country_frame(index, country_code, period_name):
    """Frame for a country that has no column at all in this period's raw data.
    For today and yesterday the values are NaN ("not known"), so the projection fills them with the country's
    weekly average at that time, exactly as it does for the same country inside the EU. A zero would be taken
    as a real measurement and never replaced. For the other periods, which are not projected, zero is kept
    so plots show 0 rather than failing."""
    fill = np.nan if period_name in ('today', 'yesterday') else 0.0
    return pd.DataFrame({country_code: pd.Series(fill, index=index)})


def extract_country_from_raw_data(raw_data_matrix, country_code):
    """
    Extract or aggregate data for a specific country from raw multi-country data
    
    Args:
        raw_data_matrix: Full data matrix with all 27 countries
        country_code: 'EU' for aggregate, 'DE' for Germany, etc.
    
    Returns:
        data_matrix: Same structure but with country-specific data
    """
    print(f"\n📊 Extracting data for: {country_code}")
    
    extracted_data = {
        'atomic_sources': {},
        'aggregates': {},
        'total_generation': {}
    }
    
    # Extract atomic sources
    for source in ATOMIC_SOURCES:
        if source not in raw_data_matrix['atomic_sources']:
            continue
        
        extracted_data['atomic_sources'][source] = {}
        
        for period_name, country_df in raw_data_matrix['atomic_sources'][source].items():
            if country_df is None or country_df.empty:
                continue
            
            if country_code == 'EU':
                # Keep all EU countries (individual, not yet summed) --
                # threshold detection needs individual country data.
                # Summing happens AFTER correction in apply_corrections_for_period.
                # IMPORTANT: country_df actually has all 36 tracked countries
                # at this point (EU + non-EU like Norway/Switzerland get
                # concatenated onto the same columns during collection), so
                # explicitly filter to real EU members here -- otherwise
                # every downstream sum (today/yesterday corrections,
                # week/year-ago stats, total_generation) silently inflates
                # with non-EU countries' generation, hydro especially given
                # Norway alone is ~90%+ hydro.
                eu_cols = country_df.columns.intersection(EU_COUNTRIES)
                extracted_data['atomic_sources'][source][period_name] = country_df[eu_cols].copy()
            else:
                # Extract single country - keep as DataFrame with country column
                if country_code in country_df.columns:
                    extracted_df = country_df[[country_code]].copy()
                    extracted_data['atomic_sources'][source][period_name] = extracted_df
                else:
                    # Country has no column for this source in this period: unknown for today and yesterday
                    # (projected from the weekly average), zero for the periods that are not projected
                    extracted_data['atomic_sources'][source][period_name] = missing_country_frame(
                        country_df.index, country_code, period_name)
    
    # Extract aggregates: per country, like the atomic sources. They include the categories that no tracked
    # source covers (Other renewable, Marine, Fossil Peat, Other), so a country and the EU are defined alike
    # and the EU is exactly the sum of its countries.
    for agg_source in AGGREGATE_SOURCES:
        if agg_source not in raw_data_matrix['aggregates']:
            continue
        
        extracted_data['aggregates'][agg_source] = {}
        
        for period_name, country_df in raw_data_matrix['aggregates'][agg_source].items():
            if country_df is None or country_df.empty:
                continue
            
            if country_code == 'EU':
                eu_cols = country_df.columns.intersection(EU_COUNTRIES)
                extracted_data['aggregates'][agg_source][period_name] = country_df[eu_cols].copy()
            elif country_code in country_df.columns:
                extracted_data['aggregates'][agg_source][period_name] = country_df[[country_code]].copy()
            else:
                # Country has no value for this aggregate: same treatment as a missing atomic source
                extracted_data['aggregates'][agg_source][period_name] = missing_country_frame(
                    country_df.index, country_code, period_name)
    
    # Extract total generation
    for period_name, country_df in raw_data_matrix['total_generation'].items():
        if country_df is None or country_df.empty:
            continue
        
        if country_code == 'EU':
            # Keep all EU countries (individual, not yet summed) --
            # threshold detection needs individual country data.
            # Same fix as atomic_sources above: filter to real EU members,
            # since country_df actually has all 36 tracked countries here.
            eu_cols = country_df.columns.intersection(EU_COUNTRIES)
            extracted_data['total_generation'][period_name] = country_df[eu_cols].copy()
        else:
            # Extract single country - keep as DataFrame with country column
            if country_code in country_df.columns:
                extracted_df = country_df[[country_code]].copy()
                extracted_data['total_generation'][period_name] = extracted_df
            else:
                # Country has no total generation column in this period: same treatment as above
                extracted_data['total_generation'][period_name] = missing_country_frame(
                    country_df.index, country_code, period_name)
    
    print(f"✓ Extracted data for {country_code}")
    return extracted_data


# ============================================================================
# PHASE 2: PROJECTION & CORRECTION
# ============================================================================

def add_derived_sources(period_data):
    """
    Add the derived series to a period's data, in place:
        total-generation  = All Renewables + All Non-Renewables
        all-low-emission  = All Renewables + Nuclear - Biomass
        all-high-emission = All Non-Renewables - Nuclear + Biomass

    Works on any period_data with the usual structure: 'atomic_sources'
    (source -> timestamp -> country -> value) plus the two aggregates at the
    top level (aggregate -> timestamp -> {'EU': value}). Must be called AFTER
    the aggregates are final (after renormalization), so the derived series
    are consistent with them and with the already-scaled atomic sources.
    Percentages are then normalized by total generation like every other
    source, in convert_corrected_data_to_plot_format.
    """
    renewables = period_data.get('all-renewables')
    non_renewables = period_data.get('all-non-renewables')
    if not renewables or not non_renewables:
        return period_data  # nothing to derive from

    atomic = period_data.get('atomic_sources', {})
    nuclear = atomic.get('nuclear', {})
    biomass = atomic.get('biomass', {})

    def source_sum(source_data, timestamp):
        # Sum across countries for one timestamp, ignoring missing (None) values
        return sum(v for v in source_data.get(timestamp, {}).values() if v is not None)

    total, low, high = {}, {}, {}
    for timestamp in renewables:
        ren = renewables[timestamp].get('EU', 0)
        non_ren = non_renewables.get(timestamp, {}).get('EU', 0)
        nuc = source_sum(nuclear, timestamp)
        bio = source_sum(biomass, timestamp)

        total[timestamp] = {'EU': ren + non_ren}
        low[timestamp] = {'EU': ren + nuc - bio}
        high[timestamp] = {'EU': non_ren - nuc + bio}

    period_data['total-generation'] = total
    period_data['all-low-emission'] = low
    period_data['all-high-emission'] = high
    return period_data


def untracked_part(agg_df, atomic_sources, components, period):
    """The part of an aggregate that none of the tracked sources account for (Other renewable and Marine for
    renewables; Fossil Peat and Other for non-renewables), per country and never negative.

    agg_df: a raw aggregate, index = timestamps, one column per country.
    Returns a DataFrame of the same shape, NaN where the aggregate itself has no value."""
    result = pd.DataFrame(np.nan, index=agg_df.index, columns=agg_df.columns)
    for country in agg_df.columns:
        tracked = pd.Series(0.0, index=agg_df.index)
        for component in components:
            component_df = atomic_sources.get(component, {}).get(period)
            if component_df is not None and country in component_df.columns:
                tracked = tracked.add(component_df[country].reindex(agg_df.index), fill_value=0.0)
        result[country] = (agg_df[country] - tracked).clip(lower=0)
    return result


def apply_projections_and_corrections(data_matrix):
    """
    Phase 2: Apply 1% threshold and correct aggregates/total_gen using atomic sources
    Uses weekly hourly averages (e.g., average of all 15:00 times from past week)
    Returns BOTH actual (uncorrected) and projected (corrected) versions for today/yesterday
    """
    print("\n" + "=" * 80)
    print("PHASE 2: PROJECTION & CORRECTION")
    print("=" * 80)
    
    corrected_data = {}
    
    # Process TODAY
    if 'today' in data_matrix['total_generation'] and 'week_ago' in data_matrix['total_generation']:
        print("\n🔧 Processing TODAY...")
        result = apply_corrections_for_period(data_matrix, 'today', 'week_ago')
        
        # Store both actual and corrected
        corrected_data['today'] = result['actual']  # Actual (solid line)
        corrected_data['today_projected'] = result['corrected']  # Projected (dashed line)
    
    # Process YESTERDAY
    if 'yesterday' in data_matrix['total_generation'] and 'week_ago' in data_matrix['total_generation']:
        print("\n🔧 Processing YESTERDAY...")
        result = apply_corrections_for_period(data_matrix, 'yesterday', 'week_ago')
        
        # Store both actual and corrected
        corrected_data['yesterday'] = result['actual']  # Actual (solid line)
        corrected_data['yesterday_projected'] = result['corrected']  # Projected (dashed line)
    
    # Historical periods (no projection needed)
    for period in ['week_ago', 'year_ago', 'two_years_ago']:
        if period in data_matrix['total_generation']:
            print(f"\n📋 Processing {period.upper()} (no projection)...")
            corrected_data[period] = build_period_data_no_projection(data_matrix, period)
    
    print("\n✓ Projection & correction complete!")
    return corrected_data


def apply_corrections_for_period(data_matrix, target_period, reference_period):
    """
    Apply component-level corrections for a specific period
    Projects ALL timestamps from 00:00 to fetch_time for consistency
    Uses hybrid approach for aggregates:
      - Today: safe summation (avoid race condition)
      - Yesterday+: delta correction (preserve untracked sources)
    Returns BOTH actual (uncorrected) and corrected versions
    """
    print(f"  Analyzing {target_period} against {reference_period}...")
    
    # Build weekly hourly averages for each atomic source
    weekly_hourly_avgs = {}
    for source in ATOMIC_SOURCES:
        if source in data_matrix['atomic_sources'] and reference_period in data_matrix['atomic_sources'][source]:
            ref_data = data_matrix['atomic_sources'][source][reference_period]
            
            # Add time column
            ref_data_with_time = ref_data.copy()
            ref_data_with_time['time'] = ref_data_with_time.index.strftime('%H:%M')
            
            # Group by time to get hourly averages across the week
            weekly_hourly_avgs[source] = ref_data_with_time.groupby('time').mean(numeric_only=True)
          
    # Weekly hourly average of the UNTRACKED part of each aggregate, per country (what "All Renewables" and
    # "All Non-Renewables" contain beyond the tracked sources). Used where the real value is not known.
    weekly_hourly_gaps = {}
    for agg_source in AGGREGATE_SOURCES:
        ref_agg = data_matrix['aggregates'].get(agg_source, {}).get(reference_period)
        if ref_agg is None:
            weekly_hourly_gaps[agg_source] = pd.DataFrame()
            continue
        
        gap_df = untracked_part(ref_agg, data_matrix['atomic_sources'], AGGREGATE_DEFINITIONS[agg_source], reference_period)
        gap_df['time'] = gap_df.index.strftime('%H:%M')
        weekly_hourly_gaps[agg_source] = gap_df.groupby('time').mean(numeric_only=True)
      
    # Get target period data
    target_atomic = {src: data_matrix['atomic_sources'][src].get(target_period) 
                     for src in ATOMIC_SOURCES if src in data_matrix['atomic_sources']}
    target_total_gen = data_matrix['total_generation'].get(target_period)
    
    if target_total_gen is None:
        return {}
    
    # Get timestamp range for TARGET period (one calendar day: 96 timestamps, or 100 on the day the
    # clocks go back and 92 on the day they go forward)
    # Create proper range from 00:00 to the last quarter hour of the target day
    # This ensures we project all time slots, even if some data is missing
    start_date = target_total_gen.index[0].normalize()  # Midnight of target day
    # DateOffset moves by a calendar day (to the next local midnight). Timedelta(days=1) would add
    # exactly 24 hours, which on a 25 hour day stops an hour early and on a 23 hour day runs an hour
    # into the next day.
    end_date = start_date + pd.DateOffset(days=1)
    full_timestamp_range = pd.date_range(start_date, end_date, freq='15min', inclusive='left', tz=target_total_gen.index.tz)
    
    # Build BOTH corrected and actual (uncorrected) data
    corrected_sources = {}
    actual_sources = {}
    correction_log = []
    
    for source in ATOMIC_SOURCES + AGGREGATE_SOURCES:
        corrected_sources[source] = {}
        actual_sources[source] = {}
    
    # Process ALL timestamps in full range (00:00 to 23:45)
    # This ensures consistent time coverage across all sources
    for timestamp in full_timestamp_range:
        time_str = timestamp.strftime('%H:%M')
        
        # Project atomic sources for this timestamp
        for source in ATOMIC_SOURCES:
            if source not in target_atomic or target_atomic[source] is None:
                continue
            
            # Initialize this timestamp for this source
            if timestamp not in corrected_sources[source]:
                corrected_sources[source][timestamp] = {}
            if timestamp not in actual_sources[source]:
                actual_sources[source][timestamp] = {}
            
            # Check if we have actual data for this timestamp
            if timestamp in target_atomic[source].index:
                source_row = target_atomic[source].loc[timestamp]
                
                # Get weekly hourly average for this source and time
                countries_to_check = set()
                if source in weekly_hourly_avgs and time_str in weekly_hourly_avgs[source].index:
                    # Check all countries that have weekly averages
                    countries_to_check.update(weekly_hourly_avgs[source].columns)
                # Also check countries that are present in current data
                countries_to_check.update(source_row.index)
                
                for country in countries_to_check:
                    # Get actual value if country exists in current timestamp
                    if country in source_row.index:
                        actual_val = source_row[country]
                    else:
                        # Country completely missing from this timestamp
                        actual_val = np.nan
                    
                    # Store actual (uncorrected) value
                    actual_sources[source][timestamp][country] = actual_val if not pd.isna(actual_val) else 0
                    
                    # Default: use actual value
                    corrected_val = actual_val if not pd.isna(actual_val) else 0
                    
                    # Get weekly hourly average for this source-country-time
                    if source in weekly_hourly_avgs and time_str in weekly_hourly_avgs[source].index:
                        if country in weekly_hourly_avgs[source].columns:
                            week_avg = weekly_hourly_avgs[source].loc[time_str, country]
                            
                            if not pd.isna(week_avg) and week_avg > 0:
                                
                                # Only replace if value is truly missing (NaN)
                                if pd.isna(actual_val):
                                    correction_log.append({
                                        'time': time_str,
                                        'source': source,
                                        'country': country,
                                        'actual': 0,
                                        'expected': week_avg,
                                        'threshold': 0
                                    })
                                    corrected_val = week_avg
                    
                    # Store corrected value
                    corrected_sources[source][timestamp][country] = corrected_val
            
            else:
                # No actual data for this timestamp - use weekly average for ALL countries
                if source in weekly_hourly_avgs and time_str in weekly_hourly_avgs[source].index:
                    for country in weekly_hourly_avgs[source].columns:
                        week_avg = weekly_hourly_avgs[source].loc[time_str, country]
                        
                        if not pd.isna(week_avg) and week_avg > 0:
                            # No actual data - store 0 for actual, weekly avg for projected
                            actual_sources[source][timestamp][country] = 0
                            corrected_sources[source][timestamp][country] = week_avg
                            
                            correction_log.append({
                                'time': time_str,
                                'source': source,
                                'country': country,
                                'actual': 0,
                                'expected': week_avg,
                                'threshold': 0
                            })
    
    # Print correction log
    if correction_log:
        print(f"\n  Detected {len(correction_log)} corrections (missing data + threshold violations):")
        for log in correction_log[:20]:  # Print first 20
            print(f"    {log['time']} | {log['country']}-{log['source']}: "
                  f"missing data → Using weekly avg {log['expected']:.1f} MW")
        if len(correction_log) > 20:
            print(f"    ... and {len(correction_log) - 20} more corrections")
    else:
        print("  ✓ No corrections needed")
    
    # The untracked part of each aggregate at the target period, per country: the REAL value where the raw
    # aggregate has data (NaN where it has none)
    untracked_target = {}
    for agg_source in AGGREGATE_SOURCES:
        agg_df = data_matrix['aggregates'].get(agg_source, {}).get(target_period)
        untracked_target[agg_source] = (
            untracked_part(agg_df, data_matrix['atomic_sources'], AGGREGATE_DEFINITIONS[agg_source], target_period)
            if agg_df is not None else None)
    
    # For every aggregate and timestamp, summed over the countries of this run (all EU members for the EU):
    #   measured  = the real untracked values
    #   projected = the real value where there is one, otherwise that country's weekly average at this time
    # so the projected line sits exactly on the measured one wherever nothing is missing, and the EU is the
    # sum of its countries.
    untracked_amounts = {}
    for agg_source in AGGREGATE_SOURCES:
        real_df = untracked_target[agg_source]
        gap_df = weekly_hourly_gaps.get(agg_source)
        countries = set()
        if real_df is not None:
            countries.update(real_df.columns)
        if gap_df is not None and not gap_df.empty:
            countries.update(gap_df.columns)
        
        for timestamp in full_timestamp_range:
            time_str = timestamp.strftime('%H:%M')
            measured = 0.0
            projected = 0.0
            for country in countries:
                real = np.nan
                if real_df is not None and country in real_df.columns and timestamp in real_df.index:
                    real = real_df.at[timestamp, country]
                if not pd.isna(real):
                    measured += real
                    projected += real
                elif gap_df is not None and country in gap_df.columns and time_str in gap_df.index:
                    gap = gap_df.at[time_str, country]
                    if not pd.isna(gap):
                        projected += gap
            untracked_amounts[(agg_source, timestamp)] = (measured, projected)
    
    # Build aggregates: tracked atomic components + the untracked part
    for agg_source in AGGREGATE_SOURCES:
        components = AGGREGATE_DEFINITIONS[agg_source]
        print(f"  Using atomic sum + untracked part for {agg_source} ({target_period})")
        
        for timestamp in full_timestamp_range:
            measured_untracked, projected_untracked = untracked_amounts[(agg_source, timestamp)]
            
            # Actual: sum actual atomic components + the real untracked part
            actual_agg_value = 0
            for component in components:
                if timestamp in actual_sources[component]:
                    actual_agg_value += sum(actual_sources[component][timestamp].values())
            actual_sources[agg_source][timestamp] = {'EU': actual_agg_value + measured_untracked}
            
            # Projected: sum corrected atomic components + the untracked part (real, else weekly average)
            projected_agg_value = 0
            for component in components:
                if timestamp in corrected_sources[component]:
                    projected_agg_value += sum(corrected_sources[component][timestamp].values())
            corrected_sources[agg_source][timestamp] = {'EU': projected_agg_value + projected_untracked}
    
    # Build corrected and actual total generation: tracked atomic sources + the untracked parts of both aggregates
    corrected_total_gen = {}
    actual_total_gen = {}
    for timestamp in full_timestamp_range:
        total_corrected = 0
        total_actual = 0
        for source in ATOMIC_SOURCES:
            if timestamp in corrected_sources[source]:
                total_corrected += sum(corrected_sources[source][timestamp].values())
            if timestamp in actual_sources[source]:
                total_actual += sum(actual_sources[source][timestamp].values())
        for agg_source in AGGREGATE_SOURCES:
            measured_untracked, projected_untracked = untracked_amounts[(agg_source, timestamp)]
            total_actual += measured_untracked
            total_corrected += projected_untracked
        corrected_total_gen[timestamp] = total_corrected
        actual_total_gen[timestamp] = total_actual
    
    # Return BOTH versions
    result = {
        'corrected': {
            'atomic_sources': corrected_sources,
            'total_generation': corrected_total_gen
        },
        'actual': {
            'atomic_sources': actual_sources,
            'total_generation': actual_total_gen
        }
    }
    
    # Add aggregates at top level for easy access
    for agg_source in AGGREGATE_SOURCES:
        result['corrected'][agg_source] = corrected_sources[agg_source]
        result['actual'][agg_source] = actual_sources[agg_source]
    
    # RENORMALIZE: Force aggregates to sum to exactly total_generation
    print(f"  🔄 Renormalizing to force aggregates sum to 100%...")
    
    for timestamp in full_timestamp_range:
        # Get the two aggregate values
        renewable_value = corrected_sources['all-renewables'][timestamp].get('EU', 0)
        non_renewable_value = corrected_sources['all-non-renewables'][timestamp].get('EU', 0)
        
        aggregate_sum = renewable_value + non_renewable_value
        
        if aggregate_sum > 0 and corrected_total_gen[timestamp] > 0:
            # Calculate normalization factor
            norm_factor = corrected_total_gen[timestamp] / aggregate_sum
            
            # Scale ALL atomic sources
            for source in ATOMIC_SOURCES:
                if timestamp in corrected_sources[source]:
                    for country in corrected_sources[source][timestamp]:
                        corrected_sources[source][timestamp][country] *= norm_factor
            
            # Scale BOTH aggregates
            corrected_sources['all-renewables'][timestamp]['EU'] *= norm_factor
            corrected_sources['all-non-renewables'][timestamp]['EU'] *= norm_factor
            
            # Update total generation (should now match exactly)
            corrected_total_gen[timestamp] *= norm_factor
    
    print(f"  ✓ Renormalization complete")
    
    # Derive Total / Low Emission / High Emission from the final, already
    # renormalized values (both the projected and the actual version).
    add_derived_sources(result['corrected'])
    add_derived_sources(result['actual'])
    
    return result


def build_period_data_no_projection(data_matrix, period):
    """
    Build period data without projection (for historical periods)
    Returns structure matching apply_corrections_for_period
    """
    atomic_sources_data = {}
    aggregate_sources_data = {}
    
    # Atomic sources
    for source in ATOMIC_SOURCES:
        if source in data_matrix['atomic_sources'] and period in data_matrix['atomic_sources'][source]:
            source_data = data_matrix['atomic_sources'][source][period]
            atomic_sources_data[source] = {}
            
            for timestamp in source_data.index:
                atomic_sources_data[source][timestamp] = {}
                for country in source_data.columns:
                    val = source_data.loc[timestamp, country]
                    atomic_sources_data[source][timestamp][country] = val if not pd.isna(val) else None
    
    # Aggregates: the raw per-country aggregates, which include the categories that no tracked source covers
    # (Other renewable, Marine, Fossil Peat, Other), summed over the countries. Where an aggregate is not
    # available, fall back to the tracked atomic sources.
    for agg_source in AGGREGATE_SOURCES:
        components = AGGREGATE_DEFINITIONS[agg_source]
        aggregate_sources_data[agg_source] = {}
        
        agg_df = data_matrix['aggregates'].get(agg_source, {}).get(period)
        if agg_df is not None and not agg_df.empty:
            for timestamp, value in agg_df.sum(axis=1, skipna=True).items():
                aggregate_sources_data[agg_source][timestamp] = {'EU': float(value)}
            continue
        
        # Get all timestamps from any component
        all_timestamps = set()
        for component in components:
            if component in atomic_sources_data:
                all_timestamps.update(atomic_sources_data[component].keys())
        
        for timestamp in all_timestamps:
            total = 0
            for component in components:
                if component in atomic_sources_data and timestamp in atomic_sources_data[component]:
                    total += sum(v for v in atomic_sources_data[component][timestamp].values() if v is not None)
            aggregate_sources_data[agg_source][timestamp] = {'EU': total}
    
    # Total generation = renewables + non-renewables (so it includes the untracked categories too)
    total_generation_data = {}
    renewables_data = aggregate_sources_data.get('all-renewables', {})
    non_renewables_data = aggregate_sources_data.get('all-non-renewables', {})
    if renewables_data and non_renewables_data:
        for timestamp in set(renewables_data) | set(non_renewables_data):
            total_generation_data[timestamp] = (renewables_data.get(timestamp, {}).get('EU', 0)
                                                + non_renewables_data.get(timestamp, {}).get('EU', 0))
    else:
        all_timestamps = set()
        for source in ATOMIC_SOURCES:
            if source in atomic_sources_data:
                all_timestamps.update(atomic_sources_data[source].keys())
        for timestamp in all_timestamps:
            total = 0
            for source in ATOMIC_SOURCES:
                if source in atomic_sources_data and timestamp in atomic_sources_data[source]:
                    total += sum(v for v in atomic_sources_data[source][timestamp].values() if v is not None)
            total_generation_data[timestamp] = total
    
    # Return structure matching apply_corrections_for_period
    result = {
        'atomic_sources': atomic_sources_data,
        'total_generation': total_generation_data
    }
    
    # Add aggregates at top level for easy access
    for agg_source, agg_data in aggregate_sources_data.items():
        result[agg_source] = agg_data
    
    # Derive Total / Low Emission / High Emission from the aggregates above
    add_derived_sources(result)
    
    return result


# ============================================================================
# PHASE 3: PLOT GENERATION
# ============================================================================

def convert_corrected_data_to_plot_format(source_type, corrected_data, country_code='EU'):
    """
    Convert corrected data structure to format expected by plotting functions
    Returns: dict with period -> DataFrame mapping
    
    Now handles properly structured data with 'today', 'today_projected', etc.
    """
    plot_data = {}
    
    for period_name, period_data in corrected_data.items():
        if not period_data:
            continue
        
        # Determine if atomic or aggregate source
        if source_type in ATOMIC_SOURCES:
            if 'atomic_sources' not in period_data or source_type not in period_data['atomic_sources']:
                continue
            source_data = period_data['atomic_sources'][source_type]
        elif source_type in AGGREGATE_SOURCES or source_type in DERIVED_SOURCES:
            if source_type not in period_data:
                continue
            source_data = period_data[source_type]
        else:
            continue
        
        total_gen_data = period_data.get('total_generation', {})
        
        # Build DataFrame
        rows = []
        for timestamp in sorted(source_data.keys()):
            # source_data[timestamp] is always a dict of country -> value,
            # for every source type and every period -- this matches what
            # the original code did unconditionally before any of these
            # fixes. Sum across countries for this source, filtered to the
            # requested selection. Without this filter, 'EU' silently
            # summed every country present, including non-EU countries
            # (Norway, Switzerland, etc.) that get stored in the same
            # combined structure -- massively inflating hydro specifically,
            # since Norway alone is ~90%+ hydro.
            timestamp_data = source_data[timestamp]
            if country_code == 'EU':
                relevant_values = [
                    v for k, v in timestamp_data.items()
                    if (k in EU_COUNTRIES or k == 'EU') and v is not None
                ]
            else:
                # Aggregate sources (all-renewables/all-non-renewables)
                # always store their value under the literal key 'EU',
                # regardless of which country is actually being processed
                # (e.g. even Germany's own data ends up as {'EU': value}
                # here) -- fall back to it when the real country_code
                # isn't present, since normal atomic per-country dicts use
                # the actual country code as the key instead.
                v = timestamp_data.get(country_code, timestamp_data.get('EU'))
                relevant_values = [v] if v is not None else []
            energy_prod = sum(relevant_values)
            
            # total_gen_data[timestamp] is a plain scalar -- unchanged from
            # the original code's treatment, no filtering needed here.
            total_gen = total_gen_data.get(timestamp, energy_prod)  # Fallback if missing
            
            if total_gen > 0:
                percentage = np.clip((energy_prod / total_gen) * 100, 0, 100)
            else:
                percentage = 0
            
            rows.append({
                'timestamp': timestamp,
                'energy_production': energy_prod,
                'total_generation': total_gen,
                'energy_percentage': percentage,
                'date': timestamp.strftime('%Y-%m-%d'),
                'time': timestamp.strftime('%H:%M')
            })
        
        if rows:
            plot_data[period_name] = pd.DataFrame(rows)
    
    return plot_data


def create_time_axis():
    """
    Create time axis for 15-minute bins
    """
    times = []
    for hour in range(24):
        for minute in [0, 15, 30, 45]:
            times.append(f"{hour:02d}:{minute:02d}")
    return times


def calculate_daily_statistics(data_dict, fetch_time=None):
    """
    Calculate daily statistics for plotting
    """
    standard_times = create_time_axis()
    stats = {}

    for period_name, df in data_dict.items():
        if df is None or len(df) == 0:
            continue

        if period_name in ['today', 'yesterday', 'today_projected', 'yesterday_projected']:
            time_indexed = df.groupby('time')[['energy_production', 'total_generation', 'energy_percentage']].mean()

            aligned_energy = time_indexed['energy_production'].reindex(standard_times)
            aligned_percentage = time_indexed['energy_percentage'].reindex(standard_times)

            if period_name in ['today', 'today_projected']:
                # Use cached fetch_time for consistent cutoff across all sources
                if fetch_time is None:
                    current_time = pd.Timestamp.now(tz='Europe/Brussels')
                else:
                    current_time = fetch_time
                cutoff_time = current_time - timedelta(minutes=TODAY_CUTOFF_MINUTES)
                cutoff_time = floor_to_15min(cutoff_time)

                try:
                    cutoff_time_str = cutoff_time.strftime('%H:%M')
                    cutoff_idx = standard_times.index(cutoff_time_str)
                except ValueError:
                    cutoff_idx = len([t for t in standard_times if t <= cutoff_time_str])

                # Interpolate only up to cutoff
                aligned_energy.iloc[:cutoff_idx] = aligned_energy.iloc[:cutoff_idx].interpolate()
                aligned_percentage.iloc[:cutoff_idx] = aligned_percentage.iloc[:cutoff_idx].interpolate()

                # Set future to NaN
                aligned_energy.iloc[cutoff_idx:] = np.nan
                aligned_percentage.iloc[cutoff_idx:] = np.nan
                
                # Fill past NaN
                aligned_energy.iloc[:cutoff_idx] = aligned_energy.iloc[:cutoff_idx].fillna(0.1)
                aligned_percentage.iloc[:cutoff_idx] = aligned_percentage.iloc[:cutoff_idx].fillna(0)
            else:
                aligned_energy = aligned_energy.interpolate().fillna(0.1)
                aligned_percentage = aligned_percentage.interpolate().fillna(0)

            stats[period_name] = {
                'time_bins': standard_times,
                'energy_mean': aligned_energy.values,
                'energy_std': np.zeros(len(standard_times)),
                'percentage_mean': aligned_percentage.values,
                'percentage_std': np.zeros(len(standard_times)),
            }

        else:
            # Multi-day periods
            unique_dates = df['date'].unique()
            daily_energy_data = []
            daily_percentage_data = []

            for date in unique_dates:
                day_data = df[df['date'] == date]
                if len(day_data) > 0:
                    time_indexed = day_data.set_index('time')[['energy_production', 'energy_percentage']].groupby(level=0).mean()
                    
                    aligned_energy = time_indexed['energy_production'].reindex(standard_times).interpolate(limit_area='inside')
                    aligned_percentage = time_indexed['energy_percentage'].reindex(standard_times).interpolate(limit_area='inside')

                    daily_energy_data.append(aligned_energy.values)
                    daily_percentage_data.append(aligned_percentage.values)

            if daily_energy_data:
                energy_array = np.array(daily_energy_data)
                percentage_array = np.array(daily_percentage_data)

                stats[period_name] = {
                    'time_bins': standard_times,
                    'energy_mean': np.nanmean(energy_array, axis=0),
                    'energy_std': np.nanstd(energy_array, axis=0),
                    'percentage_mean': np.nanmean(percentage_array, axis=0),
                    'percentage_std': np.nanstd(percentage_array, axis=0),
                }

    return stats


def plot_analysis(stats_data, source_type, output_file_base, country_code='EU'):
    """
    Create two separate plots - percentage and absolute
    Returns tuple of (percentage_file, absolute_file)
    
    Args:
        stats_data: Statistical data for plotting
        source_type: Energy source type
        output_file_base: Base filename for output
        country_code: Country code (EU, DE, MD, etc.)
    """
    if not stats_data:
        print("No data for plotting")
        return None, None
    
    # Calculate dynamic years for legend labels
    from datetime import datetime
    current_year = datetime.now().year
    previous_year = current_year - 1
    two_years_ago = current_year - 2
    
    def draw_flag_placeholder(fig, country_code, size=100):
        """
        Draw a placeholder for flag - colored rectangle with country code
        3:2 aspect ratio (standard flag proportion)
        
        Args:
            fig: matplotlib figure
            country_code: 'EU', 'DE', 'MD', etc.
            size: pixel size (width=height for square)
        """
        # Create rectangular flag area - positioned for 12×12 canvas
        # x=0.1, y=0.85, width=0.075, height=0.05
        ax_flag = fig.add_axes([0.06, 0.905, 0.09, 0.06])
        
        # Country-specific colors (or default blue)
        colors_map = {
            'EU': '#003399',    # EU blue
            'DE': '#000000',    # Germany black
            'MD': '#0046AE',    # Moldova blue
            'FR': '#0055A4',    # France blue
            'ES': '#AA151B',    # Spain red
        }
        bg_color = colors_map.get(country_code, '#4A90E2')  # Default blue
        
        # Draw colored rectangle
        ax_flag.add_patch(plt.Rectangle((0, 0), 1, 1, 
                                         facecolor=bg_color, 
                                         edgecolor='#CCCCCC', 
                                         linewidth=2))
        
        # Add country code in white
        ax_flag.text(0.5, 0.5, country_code, 
                    color='white', 
                    fontsize=14,
                    fontweight='bold',
                    ha='center', va='center')
        
        ax_flag.set_xlim(0, 1)
        ax_flag.set_ylim(0, 1)
        ax_flag.axis('off')
        
        return ax_flag
    
    def load_flag(fig, country_code):
        """
        Load real flag PNG or fall back to placeholder
        3:2 aspect ratio (standard flag proportion)
        
        Args:
            fig: matplotlib figure
            country_code: 'EU', 'DE', 'MD', etc.
        
        Returns:
            axes object for the flag
        """
        import os
        from matplotlib import image as mpimg
        
        # Try to load PNG flag (matplotlib compatible)
        flag_path = f'flags/{country_code}.png'
        
        if os.path.exists(flag_path):
            try:
                # Create axes for flag - positioned for 12×12 canvas
                # x=0.1, y=0.85, width=0.075, height=0.05
                ax_flag = fig.add_axes([0.06, 0.905, 0.09, 0.06])
                
                # Load and display PNG
                flag_img = mpimg.imread(flag_path)
                ax_flag.imshow(flag_img, aspect='auto')
                ax_flag.axis('off')
                ax_flag.set_zorder(10)  # Put flag axes on top of everything

                print(f"  ✓ Loaded flag: {flag_path}")
                return ax_flag
            except Exception as e:
                print(f"  ⚠ Could not load {flag_path}: {e}")
                print(f"  → Using placeholder instead")
                return draw_flag_placeholder(fig, country_code)
        else:
            print(f"  ℹ Flag PNG not found: {flag_path}")
            print(f"  → Using placeholder (run GitHub Actions to generate PNGs)")
            return draw_flag_placeholder(fig, country_code)

    colors = {
        'today': '#FF4444',
        'yesterday': '#FF8800',
        'week_ago': '#4444FF',
        'year_ago': '#44AA44',
        'two_years_ago': '#AA44AA',
        'today_projected': '#FF4444',
        'yesterday_projected': '#FF8800'
    }

    linestyles = {
        'today': '-',
        'yesterday': '-',
        'week_ago': '-',
        'year_ago': '-',
        'two_years_ago': '-',
        'today_projected': (0, (2, 2)),  # Equal: 2pt dash, 2pt gap (tighter pattern)
        'yesterday_projected': (0, (2, 2))  # Equal: 2pt dash, 2pt gap
    }

    labels = {
        'today': 'Today',
        'yesterday': 'Yesterday',
        'week_ago': 'Last Week',
        'year_ago': f'Same Week {previous_year}',
        'two_years_ago': f'Same Week {two_years_ago}',
        'today_projected': 'Today (Projected)',
        'yesterday_projected': 'Yesterday (Projected)'
    }

    time_labels = create_time_axis()
    
    # Calculate x-axis tick positions (every 4 hours) + add 24:00 at end
    tick_positions = list(range(0, len(time_labels), 16))  # Every 4 hours (16 * 15min = 4h)
    tick_positions.append(len(time_labels))  # Add position for 24:00
    
    tick_labels_axis = [time_labels[i] if i < len(time_labels) else '' for i in tick_positions[:-1]]
    tick_labels_axis.append('24:00')  # Add 24:00 label at the end
    
    source_name = DISPLAY_NAMES[source_type]
    
    # Shorten aggregate names for plot titles (but keep full names in dropdown)
    if source_name == 'All Renewables':
        source_name = 'Renewables'
    elif source_name == 'All Non-Renewables':
        source_name = 'Non-Renewables'
    
    # Order for 2-column legend:
    # Plot order: historical first (background), then today/yesterday last (foreground on top)
    # This ensures red (today) and orange (yesterday) are clearly visible
    plot_order = ['two_years_ago', 'year_ago', 'week_ago',
                  'yesterday_projected', 'yesterday', 'today_projected', 'today']
    
    # Generate output filenames
    output_file_percentage = output_file_base.replace('.png', '_percentage.png')
    output_file_absolute = output_file_base.replace('.png', '_absolute.png')
    
    # ========================================================================
    # PLOT 1: PERCENTAGE
    # ========================================================================
    fig1, ax1 = plt.subplots(figsize=(12, 12))  # Canvas: 12 wide × 12 tall

    from matplotlib.patches import Rectangle

    # After creating your axis (ax), before plotting data:
    # Add rectangle: (x, y, width, height) in axis coordinates
    banner = Rectangle(
        (0, 0.86),           # Bottom-left corner (x, y) - starts at 87% height
        1.0,                 # Width: full width of plot (0 to 1)
        0.14,                # Height: 14% of plot height
        transform=fig1.transFigure,  # Use axis coordinates (0-1 range)
        facecolor='#EBEBEB',   #
        edgecolor='none',
        zorder=0,            # Behind everything
    )
    fig1.patches.append(banner)  # Add to figure, not axis
  
    # Set exact plot area positioning
    plt.subplots_adjust(left=0.15, right=0.94, top=0.83, bottom=0.25)    
  
    # Add flag (top-left) - loads real SVG or uses placeholder
    load_flag(fig1, country_code)
    
    # Add country name below flag (figure coordinates)
    country_display = COUNTRY_DISPLAY_NAMES.get(country_code, country_code)
    fig1.text(0.105, 0.897, country_display,
             fontsize=16, fontweight='normal',
             ha='center', va='top',
             color='#333')
        
  
    # Titles in figure coordinates (not axes coordinates)
    # Main title
    fig1.text(0.55, 0.965, 'Electricity Generation',
             fontsize=36, fontweight='bold',
             ha='center', va='top')
    
    # Subtitle
    fig1.text(0.55, 0.91, f'{source_name} · Fraction of Total',
             fontsize=28, fontweight='normal',
             ha='center', va='top')
    ax1.set_xlabel('Time of Day (Brussels)', fontsize=24, fontweight='bold', labelpad=10)
    ax1.set_ylabel('Electrical Power (%)', fontsize=24, fontweight='bold', labelpad=10)

    max_percentage = 0

    for period_name in plot_order:
        if period_name not in stats_data:
            continue
            
        data = stats_data[period_name]
        if 'percentage_mean' not in data or len(data['percentage_mean']) == 0:
            continue

        color = colors.get(period_name, 'gray')
        linestyle = linestyles.get(period_name, '-')
        label = labels.get(period_name, period_name)

        x_values = np.arange(len(data['percentage_mean']))
        y_values = data['percentage_mean'].copy()
        max_percentage = max(max_percentage, np.nanmax(y_values))

        if period_name in ['today', 'today_projected']:
            mask = ~np.isnan(y_values)
            if np.any(mask):
                x_values = x_values[mask]
                y_values = y_values[mask]
            else:
                continue

        ax1.plot(x_values, y_values, color=color, linestyle=linestyle, linewidth=6, label=label, marker='')

        if period_name in ['week_ago', 'year_ago', 'two_years_ago'] and 'percentage_std' in data:
            std_values = data['percentage_std'][:len(x_values)]
            upper_bound = y_values + std_values
            lower_bound = y_values - std_values
            max_percentage = max(max_percentage, np.nanmax(upper_bound))
            ax1.fill_between(x_values, lower_bound, upper_bound, color=color, alpha=0.2)

    ax1.tick_params(axis='both', labelsize=22, length=8, pad=8)
    ax1.set_ylim(0, max_percentage * 1.20 if max_percentage > 0 else 50)  # 20% headroom
    
    # Set x-axis time labels
    ax1.set_xlim(0, len(time_labels))
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels(tick_labels_axis)
    
    ax1.grid(True, linestyle='--', alpha=0.7, linewidth=1.5)
    
    # Reorder legend for 3-2-2 layout:
    # Row 1: Previous Week, Last Year, Two Years Ago
    # Row 2: Yesterday, Yesterday (Projected), [empty]
    # Row 3: Today, Today (Projected), [empty]
    handles, labels_list = ax1.get_legend_handles_labels()
    legend_order = ['week_ago', 'year_ago', 'two_years_ago',
                    'today', 'yesterday',
                    'today_projected', 'yesterday_projected']
    
    # Create ordered handles/labels matching desired legend layout
    ordered_handles = []
    ordered_labels = []
    label_to_handle = dict(zip(labels_list, handles))
    
    for period in legend_order:
        period_label = labels.get(period, period)
        if period_label in label_to_handle:
            ordered_handles.append(label_to_handle[period_label])
            ordered_labels.append(period_label)
    
    ax1.legend(ordered_handles, ordered_labels, 
              loc='upper left', bbox_to_anchor=(0.14, 0.1625),  # Figure coordinates
              bbox_transform=fig1.transFigure,  # Use figure coordinate system
              ncol=3, fontsize=18, frameon=False)
    
    # Add watermark (bottom-left) and timestamp (bottom-right)
    from datetime import datetime
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M UTC')
    
    # Watermark (left) - aligned with plot left edge
    fig1.text(0.15, 0.035, "eu-electricity.eu",
              ha='left', va='top',
              fontsize=12, color='#666',
              style='italic')
    
    # Timestamp (right) - aligned with plot right edge
    fig1.text(0.94, 0.04, f"Generated: {timestamp}",
              ha='right', va='top',
              fontsize=12, color='#666',
              style='italic')
    
    plt.savefig(output_file_percentage, dpi=150)
    print(f"  ✓ Saved percentage plot: {output_file_percentage}")
    plt.close()
    
    # ========================================================================
    # PLOT 2: ABSOLUTE
    # ========================================================================
    fig2, ax2 = plt.subplots(figsize=(12, 12))  # Canvas: 12 wide × 12 tall
        
    from matplotlib.patches import Rectangle

    # After creating your axis (ax), before plotting data:
    # Add rectangle: (x, y, width, height) in axis coordinates
    banner = Rectangle(
        (0, 0.86),           # Bottom-left corner (x, y) - starts at 87% height
        1.0,                 # Width: full width of plot (0 to 1)
        0.14,                # Height: 14% of plot height
        transform=fig2.transFigure,  # Use axis coordinates (0-1 range)
        facecolor='#EBEBEB',   #
        edgecolor='none',
        zorder=0,            # Behind everything
    )
    fig2.patches.append(banner)  # Add to figure, not axis

    # Set exact plot area positioning
    plt.subplots_adjust(left=0.15, right=0.94, top=0.83, bottom=0.25)
    
    # Add flag (top-left) - loads real SVG or uses placeholder
    load_flag(fig2, country_code)
    
    # Add country name below flag (figure coordinates)
    fig2.text(0.105, 0.897, country_display,
             fontsize=16, fontweight='normal',
             ha='center', va='top',
             color='#333')
    
    # Titles in figure coordinates (not axes coordinates)
    # Main title
    fig2.text(0.55, 0.965, 'Electricity Generation',
             fontsize=36, fontweight='bold',
             ha='center', va='top')
    
    # Subtitle
    fig2.text(0.55, 0.91, f'{source_name} · Absolute Values',
             fontsize=28, fontweight='normal',
             ha='center', va='top')
    ax2.set_xlabel('Time of Day (Brussels)', fontsize=24, fontweight='bold', labelpad=10)
    ax2.set_ylabel('Electrical Power (GW)', fontsize=24, fontweight='bold', labelpad=10)

    max_energy = 0

    for period_name in plot_order:
        if period_name not in stats_data:
            continue
            
        data = stats_data[period_name]
        if 'energy_mean' not in data or len(data['energy_mean']) == 0:
            continue

        color = colors.get(period_name, 'gray')
        linestyle = linestyles.get(period_name, '-')
        label = labels.get(period_name, period_name)

        x_values = np.arange(len(data['energy_mean']))
        # Convert MW to GW
        y_values = data['energy_mean'].copy() / 1000
        max_energy = max(max_energy, np.nanmax(y_values))

        if period_name in ['today', 'today_projected']:
            mask = ~np.isnan(y_values)
            if np.any(mask):
                x_values = x_values[mask]
                y_values = y_values[mask]
            else:
                continue

        ax2.plot(x_values, y_values, color=color, linestyle=linestyle, linewidth=6, label=label, marker='')

        if period_name in ['week_ago', 'year_ago', 'two_years_ago'] and 'energy_std' in data:
            # Convert MW to GW for std as well
            std_values = data['energy_std'][:len(x_values)] / 1000
            upper_bound = y_values + std_values
            lower_bound = y_values - std_values
            max_energy = max(max_energy, np.nanmax(upper_bound))
            ax2.fill_between(x_values, lower_bound, upper_bound, color=color, alpha=0.2)

    ax2.tick_params(axis='both', labelsize=22, length=8, pad=8)
    ax2.set_ylim(0, max_energy * 1.20)  # 20% headroom
    
    # Set x-axis time labels
    ax2.set_xlim(0, len(time_labels))
    ax2.set_xticks(tick_positions)
    ax2.set_xticklabels(tick_labels_axis)
    
    ax2.grid(True, linestyle='--', alpha=0.7, linewidth=1.5)
    
    # ========================================================================
    # AUTO UNIT CONVERSION: Check y-tick spacing and convert GW→MW→kW if needed
    # ========================================================================
    yticks = ax2.get_yticks()
    if len(yticks) > 1:
        tick_spacing = yticks[1] - yticks[0]
        
        # Determine appropriate unit
        if tick_spacing < 0.00001:  # Less than 0.01 MW = 10 kW
            unit_label = 'Electrical Power (kW)'
            conversion_factor = 1000000  # GW to kW
            unit_name = 'kW'
        elif tick_spacing < 0.01:  # Less than 10 MW
            unit_label = 'Electrical Power (MW)'
            conversion_factor = 1000  # GW to MW
            unit_name = 'MW'
        else:
            unit_label = None  # Keep GW
            conversion_factor = 1
            unit_name = 'GW'
        
        # If conversion needed, clear and replot
        if unit_label is not None:
            print(f"  → Converting to {unit_name} (tick spacing: {tick_spacing:.6f} GW)")
            
            # Clear the plot
            ax2.clear()
            
            # Replot all data with converted units
            max_energy_converted = 0
            for period_name in plot_order:
                if period_name not in stats_data:
                    continue
                    
                data = stats_data[period_name]
                if 'energy_mean' not in data or len(data['energy_mean']) == 0:
                    continue
            
                color = colors.get(period_name, 'gray')
                linestyle = linestyles.get(period_name, '-')
                label = labels.get(period_name, period_name)
            
                x_values = np.arange(len(data['energy_mean']))
                # Convert MW to target unit (kW or MW instead of GW)
                y_values = data['energy_mean'].copy() / 1000 * conversion_factor
                max_energy_converted = max(max_energy_converted, np.nanmax(y_values))
            
                if period_name in ['today', 'today_projected']:
                    mask = ~np.isnan(y_values)
                    if np.any(mask):
                        x_values = x_values[mask]
                        y_values = y_values[mask]
                    else:
                        continue
            
                ax2.plot(x_values, y_values, color=color, linestyle=linestyle, linewidth=6, label=label, marker='')
            
                if period_name in ['week_ago', 'year_ago', 'two_years_ago'] and 'energy_std' in data:
                    # Convert std values to target unit
                    std_values = data['energy_std'][:len(x_values)] / 1000 * conversion_factor
                    upper_bound = y_values + std_values
                    lower_bound = y_values - std_values
                    max_energy_converted = max(max_energy_converted, np.nanmax(upper_bound))
                    ax2.fill_between(x_values, lower_bound, upper_bound, color=color, alpha=0.2)
            
            # Reapply formatting
            ax2.set_xlabel('Time of Day (Brussels)', fontsize=24, fontweight='bold', labelpad=10)
            ax2.set_ylabel(unit_label, fontsize=24, fontweight='bold', labelpad=10)
            ax2.tick_params(axis='both', labelsize=22, length=8, pad=8)
            ax2.set_ylim(0, max_energy_converted * 1.20)
            ax2.set_xlim(0, len(time_labels))
            ax2.set_xticks(tick_positions)
            ax2.set_xticklabels(tick_labels_axis)
            ax2.grid(True, linestyle='--', alpha=0.7, linewidth=1.5)
    
    # Reorder legend to match percentage plot (3-2-2 layout)
    handles2, labels_list2 = ax2.get_legend_handles_labels()
    
    ordered_handles2 = []
    ordered_labels2 = []
    label_to_handle2 = dict(zip(labels_list2, handles2))
    
    for period in legend_order:
        period_label = labels.get(period, period)
        if period_label in label_to_handle2:
            ordered_handles2.append(label_to_handle2[period_label])
            ordered_labels2.append(period_label)
    
    ax2.legend(ordered_handles2, ordered_labels2,
              loc='upper left', bbox_to_anchor=(0.14, 0.1625),  # Figure coordinates
              bbox_transform=fig2.transFigure,  # Use figure coordinate system
              ncol=3, fontsize=18, frameon=False)
    
    # Add watermark (bottom-left) and timestamp (bottom-right)
    # Watermark (left) - aligned with plot left edge
    fig2.text(0.15, 0.035, "eu-electricity.eu",
              ha='left', va='top',
              fontsize=12, color='#666',
              style='italic')
    
    # Timestamp (right) - aligned with plot right edge
    fig2.text(0.94, 0.04, f"Generated: {timestamp}",
              ha='right', va='top',
              fontsize=12, color='#666',
              style='italic')
    
    plt.savefig(output_file_absolute, dpi=150)
    print(f"  ✓ Saved absolute plot: {output_file_absolute}")
    plt.close()
    
    return output_file_percentage, output_file_absolute


def generate_plot_for_source(source_type, corrected_data, output_file_base, fetch_time=None, country_code='EU'):
    """
    Phase 3: Generate plot for a specific source from corrected data
    """
    print(f"\n" + "=" * 80)
    print(f"PHASE 3: PLOT GENERATION - {DISPLAY_NAMES[source_type].upper()}")
    print("=" * 80)
    
    # Convert corrected data to plot format
    plot_data = convert_corrected_data_to_plot_format(source_type, corrected_data, country_code=country_code)
    
    if not plot_data:
        print(f"✗ No data available for {source_type} (skipping)")
        return None, None
    
    # Calculate statistics (pass fetch_time for consistent cutoff)
    stats_data = calculate_daily_statistics(plot_data, fetch_time=fetch_time)
    
    # Create plots (returns percentage and absolute files)
    percentage_file, absolute_file = plot_analysis(stats_data, source_type, output_file_base, country_code=country_code)
    
    return percentage_file, absolute_file


# ==============================================================================
# PHASE 4: SUMMARY TABLE UPDATE
# ==============================================================================

def calculate_period_totals(period_data, period_name, country_code='EU'):
    """
    Calculate total production (GWh) and percentages for a period
    Returns dict: {source_name: {'gwh': value, 'percentage': value}}
    """
    if not period_data:
        return {}
    
    totals = {}
    
    # Get total generation -- plain scalar sum, unchanged from the original
    total_gen_data = period_data.get('total_generation', {})
    # Convert MW to GWh: MW * 0.25 hours (15-min intervals) / 1000
    total_gen_gwh = sum(total_gen_data.values()) * 0.25 / 1000
    
    def eu_country_sum(countries):
        # countries is always a dict of country -> value here, matching
        # what the original code did unconditionally. Sum filtered to the
        # requested selection -- without this filter, 'EU' silently summed
        # every country present, including non-EU countries (Norway,
        # Switzerland, etc.) stored in the same combined structure --
        # massively inflating hydro specifically, since Norway alone is
        # ~90%+ hydro. This is what fed the Summary Table's Yesterday/Last
        # Week columns with an inflated value.
        # For individual countries (including non-EU ones like Norway),
        # filter to just that one country instead -- otherwise Norway's own
        # summary table would incorrectly zero out entirely, since 'NO'
        # isn't in EU_COUNTRIES.
        if country_code == 'EU':
            return sum(v for k, v in countries.items() if (k in EU_COUNTRIES or k == 'EU') and v is not None)
        else:
            # Same fallback as convert_corrected_data_to_plot_format --
            # aggregate sources always store their value under the literal
            # key 'EU', regardless of which country is actually being
            # processed, so fall back to it when the real country_code
            # isn't present as a key.
            v = countries.get(country_code, countries.get('EU'))
            return v if v is not None else 0
    
    # Calculate for atomic sources
    for source in ATOMIC_SOURCES:
        if 'atomic_sources' not in period_data or source not in period_data['atomic_sources']:
            continue
        
        source_data = period_data['atomic_sources'][source]
        
        # Sum all countries (EU-filtered), all timestamps
        source_total_mw = 0
        for timestamp, countries in source_data.items():
            source_total_mw += eu_country_sum(countries)
        
        # Convert MW to GWh: MW * hours / 1000
        # For 15-minute intervals, each reading represents 0.25 hours
        source_gwh = source_total_mw * 0.25 / 1000
        percentage = (source_gwh / total_gen_gwh * 100) if total_gen_gwh > 0 else 0
        
        totals[source] = {
            'gwh': source_gwh,
            'percentage': percentage
        }
    
    # Calculate for aggregates and derived series
    for agg_source in AGGREGATE_SOURCES + DERIVED_SOURCES:
        if agg_source not in period_data:
            continue
        
        agg_data = period_data[agg_source]
        
        # Sum all timestamps (EU-filtered)
        agg_total_mw = 0
        for timestamp, countries in agg_data.items():
            agg_total_mw += eu_country_sum(countries)
        
        # Convert MW to GWh: MW * 0.25 hours (15-min intervals) / 1000
        agg_gwh = agg_total_mw * 0.25 / 1000
        percentage = (agg_gwh / total_gen_gwh * 100) if total_gen_gwh > 0 else 0
        
        totals[agg_source] = {
            'gwh': agg_gwh,
            'percentage': percentage
        }
    # After calculating all sources, fix denominator to be consistent
    if 'all-renewables' in totals and 'all-non-renewables' in totals:
        true_total = totals['all-renewables']['gwh'] + totals['all-non-renewables']['gwh']
        if true_total > 0:
            for source in totals:
                totals[source]['percentage'] = totals[source]['gwh'] / true_total * 100
    return totals


def get_or_create_country_sheet(gc, drive_service, country_code='EU'):
    """
    Get or create a country-specific Google Sheet and move to correct Drive folder
    Sets permissions: Anyone with link can view
    SAVES sheet ID to drive_links.json for sharing with other scripts
    
    FIXED: Now preserves Intraday, Yesterday, Monthly, and Trends sections
    
    Args:
        gc: gspread client
        drive_service: Google Drive API service
        country_code: 'EU', 'DE', 'ES', etc.
    
    Returns:
        spreadsheet: gspread Spreadsheet object
    """
    import json
    import os
    
    sheet_name = f"{country_code} Electricity Production Data"
    spreadsheet = None
    is_new_sheet = False
    
    # Try to get from JSON first
    drive_links_file = 'plots/drive_links.json'
    if os.path.exists(drive_links_file):
        try:
            with open(drive_links_file, 'r') as f:
                links = json.load(f)
                
            # Check if we have this country's sheet ID
            if country_code in links and 'data_sheet_id' in links[country_code]:
                sheet_id = links[country_code]['data_sheet_id']
                try:
                    spreadsheet = gc.open_by_key(sheet_id)
                    # A trashed file is still fully openable by ID via the
                    # Drive API until it's permanently deleted -- so
                    # open_by_key succeeding here doesn't mean the sheet is
                    # actually still in use. Explicitly check trashed status
                    # and treat a trashed sheet as not-found, so it falls
                    # through to the by-name lookup / create-new logic
                    # below instead of silently reopening and writing to a
                    # deleted sheet indefinitely.
                    if drive_service:
                        file_meta = drive_service.files().get(fileId=sheet_id, fields='trashed').execute()
                        if file_meta.get('trashed'):
                            print(f"  ⚠ Sheet ID in JSON points to a trashed sheet, will search by name")
                            spreadsheet = None
                        else:
                            print(f"✓ Opened existing sheet from JSON: {sheet_name}")
                    else:
                        print(f"✓ Opened existing sheet from JSON: {sheet_name}")
                except:
                    print(f"  ⚠ Sheet ID in JSON is invalid, will search by name")
        except:
            pass
    
    # If not found in JSON, try to open by name
    if spreadsheet is None:
        try:
            spreadsheet = gc.open(sheet_name)
            print(f"✓ Opened existing sheet by name: {sheet_name}")
        except gspread.SpreadsheetNotFound:
            # Create new sheet
            spreadsheet = gc.create(sheet_name)
            print(f"✓ Created new sheet: {sheet_name}")
            is_new_sheet = True
            
            # Set permissions: Anyone with link can view
            try:
                permission = {'type': 'anyone', 'role': 'reader'}
                drive_service.permissions().create(
                    fileId=spreadsheet.id,
                    body=permission,
                    fields='id'
                ).execute()
                print(f"  ✓ Set permissions: Anyone with link can view")
            except Exception as e:
                # Permission might already exist
                if 'already exists' not in str(e).lower():
                    print(f"  ⚠ Could not set permissions: {e}")
    
    # Move to correct Drive folder structure (ALWAYS check, not just for new sheets)
    try:
        # Find root folder
        query = "name='EU-Electricity-Plots' and mimeType='application/vnd.google-apps.folder' and trashed=false"
        results = drive_service.files().list(q=query, spaces='drive', fields='files(id)').execute()
        folders = results.get('files', [])
        
        if folders:
            root_folder_id = folders[0]['id']
            
            # Find or create country folder
            query = f"name='{country_code}' and '{root_folder_id}' in parents and mimeType='application/vnd.google-apps.folder' and trashed=false"
            results = drive_service.files().list(q=query, spaces='drive', fields='files(id)').execute()
            country_folders = results.get('files', [])
            
            if country_folders:
                country_folder_id = country_folders[0]['id']
            else:
                # Create country folder
                file_metadata = {
                    'name': country_code,
                    'mimeType': 'application/vnd.google-apps.folder',
                    'parents': [root_folder_id]
                }
                folder = drive_service.files().create(body=file_metadata, fields='id').execute()
                country_folder_id = folder.get('id')
                print(f"  ✓ Created folder: EU-Electricity-Plots/{country_code}/")
            
            # Check if sheet is already in correct folder
            file = drive_service.files().get(fileId=spreadsheet.id, fields='parents').execute()
            current_parents = file.get('parents', [])
            
            if country_folder_id not in current_parents:
                # Move sheet to country folder
                previous_parents = ",".join(current_parents)
                drive_service.files().update(
                    fileId=spreadsheet.id,
                    addParents=country_folder_id,
                    removeParents=previous_parents,
                    fields='id, parents'
                ).execute()
                print(f"  ✓ Moved to: EU-Electricity-Plots/{country_code}/")
            else:
                print(f"  ✓ Already in: EU-Electricity-Plots/{country_code}/")
            
    except Exception as e:
        print(f"  ⚠ Could not move to Drive folder: {e}")
    
    # Save sheet ID to JSON with PRESERVATION of existing sections
    try:
        # Load existing links
        links = {}
        if os.path.exists(drive_links_file):
            with open(drive_links_file, 'r') as f:
                links = json.load(f)
        
        # PRESERVE all existing sections for this country
        preserved_sections = {}
        if country_code in links:
            for section in ['Intraday', 'Yesterday', 'Monthly', 'Trends']:
                if section in links[country_code]:
                    preserved_sections[section] = links[country_code][section]
            if preserved_sections:
                print(f"  💾 Preserving existing sections: {', '.join(preserved_sections.keys())}")
        
        # Initialize country if needed
        if country_code not in links:
            links[country_code] = {}
        
        # Update ONLY data_sheet_id
        links[country_code]['data_sheet_id'] = spreadsheet.id
        
        # RESTORE all preserved sections
        for section_name, section_data in preserved_sections.items():
            links[country_code][section_name] = section_data
        
        if preserved_sections:
            print(f"  ✓ Restored preserved sections: {', '.join(preserved_sections.keys())}")
        
        # Save back
        os.makedirs('plots', exist_ok=True)
        with open(drive_links_file, 'w') as f:
            json.dump(links, f, indent=2)
        
        print(f"  ✓ Saved sheet ID to drive_links.json")
    except Exception as e:
        print(f"  ⚠ Could not save to JSON: {e}")
    
    return spreadsheet


# ============================================================================
# GOOGLE SHEETS ACCESS: few, paced and retried requests
# ============================================================================
# Every Sheets request goes through PacedHTTPClient, which
#   - keeps at least SHEETS_MIN_GAP_SECONDS between two requests, so this script on its own can never
#     exceed about 55 requests a minute (Google's default limit is 60 reads and 60 writes a minute per
#     user, and all workflows share one service account),
#   - retries rate-limit (429) and server errors with growing waits instead of failing silently,
#   - counts the requests, so the run log shows what was used (print_sheets_summary).
SHEETS_MIN_GAP_SECONDS = 1.1
SHEETS_RETRY_STATUS = (429, 500, 502, 503, 504)
SHEETS_MAX_ATTEMPTS = 4
SHEETS_STATS = {'reads': 0, 'writes': 0, 'retries': 0, 'waited_seconds': 0.0}
_last_sheets_request = [0.0]
_SHEETS_CLIENT = {}

if GSPREAD_AVAILABLE:
    class PacedHTTPClient(_GspreadHTTPClient):
        def request(self, method, endpoint, *args, **kwargs):
            for attempt in range(SHEETS_MAX_ATTEMPTS):
                gap = SHEETS_MIN_GAP_SECONDS - (time.monotonic() - _last_sheets_request[0])
                if gap > 0:
                    time.sleep(gap)
                    SHEETS_STATS['waited_seconds'] += gap
                _last_sheets_request[0] = time.monotonic()
                SHEETS_STATS['reads' if str(method).lower() == 'get' else 'writes'] += 1
                try:
                    return super().request(method, endpoint, *args, **kwargs)
                except gspread.exceptions.APIError as e:
                    status = getattr(e.response, 'status_code', None)
                    if status not in SHEETS_RETRY_STATUS or attempt == SHEETS_MAX_ATTEMPTS - 1:
                        raise
                    reason = f"HTTP {status}"
                except (_requests.exceptions.ConnectionError, _requests.exceptions.Timeout) as e:
                    if attempt == SHEETS_MAX_ATTEMPTS - 1:
                        raise
                    reason = type(e).__name__
                wait = 10 * 2 ** attempt          # 10 s, 20 s, 40 s
                print(f"  ⚠ Google Sheets request failed ({reason}), retrying in {wait}s...")
                SHEETS_STATS['retries'] += 1
                SHEETS_STATS['waited_seconds'] += wait
                time.sleep(wait)


def get_sheets_client(creds_dict):
    """One authorised Sheets client for the whole run (instead of a new one per country)."""
    if 'gc' not in _SHEETS_CLIENT:
        scope = ['https://www.googleapis.com/auth/spreadsheets', 'https://www.googleapis.com/auth/drive']
        credentials = Credentials.from_service_account_info(creds_dict, scopes=scope)
        _SHEETS_CLIENT['gc'] = gspread.authorize(credentials, http_client=PacedHTTPClient)
    return _SHEETS_CLIENT['gc']


def print_sheets_summary():
    st = SHEETS_STATS
    print(f"\n📊 Google Sheets requests this run: {st['reads']} reads, {st['writes']} writes "
          f"({st['retries']} retries, {st['waited_seconds']:.0f}s spent pacing or waiting)")


def load_sheet_state(country_code, links_file='plots/drive_links.json'):
    """What drive_links.json remembers about a country's spreadsheet: its id and the day of its last full check."""
    try:
        with open(links_file, 'r') as f:
            entry = json.load(f).get(country_code, {})
        return {'data_sheet_id': entry.get('data_sheet_id'), 'sheet_checked': entry.get('sheet_checked')}
    except Exception:
        return {}   # unreadable or missing: the full check simply runs again


def save_sheet_state(country_code, links_file='plots/drive_links.json', **fields):
    """Remember something about a country's spreadsheet in drive_links.json (never fatal)."""
    try:
        links = {}
        if os.path.exists(links_file):
            with open(links_file, 'r') as f:
                links = json.load(f)
        links.setdefault(country_code, {}).update(fields)
        tmp = links_file + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(links, f, indent=2)
        os.replace(tmp, links_file)
    except Exception as e:
        print(f"  ⚠ Could not save sheet state for {country_code}: {e}")


def read_monthly_tables(gc, spreadsheet_id, worksheet_names):
    """Read the monthly baseline worksheets in ONE request.
    Returns {worksheet name: rows or None}. Rows are padded to equal length, like get_all_values."""
    from gspread.utils import fill_gaps
    ranges = [f"'{name}'" for name in worksheet_names]            # the whole worksheet, exactly what get_all_values read
    tables = {}
    try:
        result = gc.http_client.values_batch_get(spreadsheet_id, ranges)
        for name, value_range in zip(worksheet_names, result.get('valueRanges', [])):
            tables[name] = fill_gaps(value_range.get('values', []))
        return tables
    except gspread.exceptions.APIError as e:
        # One missing worksheet makes Google reject the whole batch. Ask one by one, as before, so the
        # worksheets that do exist still load.
        print(f"  ⚠ Batched baseline read failed ({e}); reading the worksheets one by one")
    for name, rng in zip(worksheet_names, ranges):
        try:
            tables[name] = fill_gaps(gc.http_client.values_get(spreadsheet_id, rng).get('values', []))
        except Exception as e:
            print(f"  ⚠ Could not load baseline data for {name}: {e}")
            tables[name] = None
    return tables


def ensure_summary_worksheet(spreadsheet, current_year, previous_year, two_years_ago):
    """The once-a-day check that 'Summary Table Data' exists, with its headers and 22 columns."""
    # Get or create worksheet
    try:
        worksheet = spreadsheet.worksheet('Summary Table Data')
        print("✓ Found existing 'Summary Table Data' worksheet")
        
        # Check if worksheet has enough columns (need 22: A-V)
        if worksheet.col_count < 22:
            print(f"  Expanding worksheet from {worksheet.col_count} to 22 columns...")
            worksheet.resize(rows=worksheet.row_count, cols=22)
            
            # Update header row with new columns
            headers = [
                'Source', 
                'Yesterday_GWh', 'Yesterday_%', 
                'LastWeek_GWh', 'LastWeek_%',
                f'YTD{current_year}_GWh', f'YTD{current_year}_%',
                f'{previous_year}_GWh', f'{previous_year}_%',
                'Last_Updated',
                'Yesterday_Change_2015_%', 'LastWeek_Change_2015_%',
                f'YTD{current_year}_Change_2015_%', f'{previous_year}_Change_2015_%',
                f'Yesterday_Change_{previous_year}_%', f'LastWeek_Change_{previous_year}_%',
                f'YTD{current_year}_Change_{previous_year}_%', f'{previous_year}_Change_{previous_year}_%',
                f'Yesterday_Change_{two_years_ago}_%', f'LastWeek_Change_{two_years_ago}_%',
                f'YTD{current_year}_Change_{two_years_ago}_%', f'{previous_year}_Change_{two_years_ago}_%'
            ]
            worksheet.update('A1:V1', [headers])
            worksheet.format('A1:V1', {'textFormat': {'bold': True}})
            print("  ✓ Worksheet expanded and header updated")
            
    except gspread.WorksheetNotFound:
        worksheet = spreadsheet.add_worksheet(title='Summary Table Data', rows=20, cols=25)
        print("✓ Created new 'Summary Table Data' worksheet")
        
        # Add headers (22 columns A-V)
        headers = [
            'Source', 
            'Yesterday_GWh', 'Yesterday_%', 
            'LastWeek_GWh', 'LastWeek_%',
            f'YTD{current_year}_GWh', f'YTD{current_year}_%',
            f'{previous_year}_GWh', f'{previous_year}_%',
            'Last_Updated',
            'Yesterday_Change_2015_%', 'LastWeek_Change_2015_%',
            f'YTD{current_year}_Change_2015_%', f'{previous_year}_Change_2015_%',
            f'Yesterday_Change_{previous_year}_%', f'LastWeek_Change_{previous_year}_%',
            f'YTD{current_year}_Change_{previous_year}_%', f'{previous_year}_Change_{previous_year}_%',
            f'Yesterday_Change_{two_years_ago}_%', f'LastWeek_Change_{two_years_ago}_%',
            f'YTD{current_year}_Change_{two_years_ago}_%', f'{previous_year}_Change_{two_years_ago}_%'
        ]
        worksheet.update('A1:V1', [headers])
        worksheet.format('A1:V1', {'textFormat': {'bold': True}})
    
    return worksheet


def update_summary_table_worksheet(corrected_data, country_code='EU'):
    """
    Update Google Sheets "Summary Table Data" worksheet with yesterday/last week data
    Uses PROJECTED (corrected) data for accuracy
    
    FIXED: Now uses 22 columns (A-V) matching monthly/trends script
    """
    if not GSPREAD_AVAILABLE:
        print("\n⚠ Skipping Google Sheets update - gspread not available")
        return
    
    print("\n" + "=" * 80)
    print("PHASE 4: UPDATE SUMMARY TABLE (GOOGLE SHEETS)")
    print("=" * 80)
    
    daily_check = True    # set to False below when today's full check was already done for this country
    try:
        # Get credentials
        google_creds_json = os.environ.get('GOOGLE_CREDENTIALS_JSON')
        if not google_creds_json:
            print("⚠ GOOGLE_CREDENTIALS_JSON not set - skipping Sheets update")
            return
        
        creds_dict = json.loads(google_creds_json)
        gc = get_sheets_client(creds_dict)
        
        # Get current date info for dynamic headers
        current_date = datetime.now()
        current_year = current_date.year      # 2026
        previous_year = current_year - 1      # 2025
        two_years_ago = current_year - 2      # 2024
        today_str = current_date.strftime('%Y-%m-%d')
        
        # The full checks (open or create the spreadsheet, is it trashed, Drive folder, does the worksheet
        # have its headers and enough rows and columns, bold rows) are done once a day per country. The runs
        # in between only read the baselines and write the values: two Sheets requests.
        state = load_sheet_state(country_code)
        spreadsheet_id = state.get('data_sheet_id')
        daily_check = not (spreadsheet_id and state.get('sheet_checked') == today_str)
        spreadsheet = None
        worksheet = None
        
        if daily_check:
            # Initialize drive service for sheet organization
            from googleapiclient.discovery import build
            from google.oauth2.service_account import Credentials as ServiceAccountCredentials
            
            credentials_drive = ServiceAccountCredentials.from_service_account_info(
                creds_dict,
                scopes=['https://www.googleapis.com/auth/drive.file']
            )
            drive_service = build('drive', 'v3', credentials=credentials_drive)
            
            # Get or create country-specific spreadsheet
            spreadsheet = get_or_create_country_sheet(gc, drive_service, country_code=country_code)
            print(f"✓ Connected to Google Sheets ({country_code}): {spreadsheet.url}  [full daily check]")
            spreadsheet_id = spreadsheet.id
            worksheet = ensure_summary_worksheet(spreadsheet, current_year, previous_year, two_years_ago)
        else:
            print(f"✓ Google Sheets ({country_code}): checked earlier today, fast path")
        
        # Calculate yesterday totals (using PROJECTED data)
        yesterday_totals = calculate_period_totals(
            corrected_data.get('yesterday_projected', {}), 
            'yesterday',
            country_code=country_code
        )
        
        # Calculate last week totals (no projection needed for historical)
        week_totals = calculate_period_totals(
            corrected_data.get('week_ago', {}),
            'week_ago',
            country_code=country_code
        )
        
        if not yesterday_totals or not week_totals:
            print("⚠ Insufficient data to update summary table")
            return
        
        # Define source order (needed for 2015 data loading)
        source_order = [
            'all-renewables',
            'solar', 'wind', 'hydro', 'biomass', 'geothermal',
            'all-non-renewables',
            'gas', 'coal', 'nuclear', 'oil', 'waste',
            # Derived rows, appended below the existing 12 so nothing already
            # there moves (rows 14 to 16)
            'all-low-emission', 'all-high-emission', 'total-generation'
        ]
        last_row = len(source_order) + 1  # row 1 is the header
        
        # Make sure the sheet has room for all rows (older sheets may be smaller)
        if worksheet is not None and worksheet.row_count < last_row:
            worksheet.resize(rows=last_row, cols=worksheet.col_count)
        
        # Load 2015, 2025, and 2024 data for change calculation
        print("  Loading baseline data (2015, 2025, 2024)...")
        data_2015 = {}
        data_2025 = {}
        data_2024 = {}
        
        # Get yesterday's month for baseline (e.g., if yesterday was Jan 5, use January)
        yesterday_date = datetime.now() - timedelta(days=1)
        baseline_month = yesterday_date.month  # e.g., 1 for January
        
        # Map source names to worksheet names
        source_to_worksheet = {
            'solar': 'Solar Monthly Production',
            'wind': 'Wind Monthly Production',
            'hydro': 'Hydro Monthly Production',
            'biomass': 'Biomass Monthly Production',
            'geothermal': 'Geothermal Monthly Production',
            'gas': 'Gas Monthly Production',
            'coal': 'Coal Monthly Production',
            'nuclear': 'Nuclear Monthly Production',
            'oil': 'Oil Monthly Production',
            'waste': 'Waste Monthly Production',
            'all-renewables': 'All Renewables Monthly Production',
            'all-non-renewables': None  # Calculated from Total - Renewables
        }
        
        # ONE request for all baseline worksheets (before: a lookup and a full read for each of them)
        total_sheet = 'Total Generation Monthly Production'
        needed_sheets = [source_to_worksheet[s_] for s_ in source_order if s_ != 'all-non-renewables' and source_to_worksheet.get(s_)]
        tables = read_monthly_tables(gc, spreadsheet_id, needed_sheets + [total_sheet])
        
        for source in source_order:
            if source == 'all-non-renewables':
                continue  # Will calculate this separately
            
            worksheet_name = source_to_worksheet.get(source)
            if not worksheet_name:
                continue
            
            try:
                values = tables.get(worksheet_name)
                
                if not values or len(values) < 2:
                    continue
                
                # Parse to find baseline data
                df = pd.DataFrame(values[1:], columns=values[0])
                df = df[df['Month'] != 'Total']
                
                # Get the monthly TOTAL for the baseline month
                month_abbr = calendar.month_abbr[baseline_month]
                month_row = df[df['Month'] == month_abbr]
                
                if month_row.empty:
                    continue
                
                # Load 2015 data
                if '2015' in df.columns:
                    monthly_total_2015 = pd.to_numeric(month_row['2015'].iloc[0], errors='coerce')
                    if not pd.isna(monthly_total_2015):
                        data_2015[source] = monthly_total_2015
                
                # Load 2025 data (previous_year)
                if '2025' in df.columns:
                    monthly_total_2025 = pd.to_numeric(month_row['2025'].iloc[0], errors='coerce')
                    if not pd.isna(monthly_total_2025):
                        data_2025[source] = monthly_total_2025
                
                # Load 2024 data (two_years_ago)
                if '2024' in df.columns:
                    monthly_total_2024 = pd.to_numeric(month_row['2024'].iloc[0], errors='coerce')
                    if not pd.isna(monthly_total_2024):
                        data_2024[source] = monthly_total_2024
                    
            except Exception as e:
                print(f"  ⚠ Could not load baseline data for {source}: {e}")
                continue
        
        # Calculate all-non-renewables from Total - Renewables for all 3 years
        if 'all-renewables' in data_2015 or 'all-renewables' in data_2025 or 'all-renewables' in data_2024:
            try:
                values = tables.get(total_sheet)
                df = pd.DataFrame(values[1:], columns=values[0])
                df = df[df['Month'] != 'Total']
                
                month_abbr = calendar.month_abbr[baseline_month]
                month_row = df[df['Month'] == month_abbr]
                
                if not month_row.empty:
                    # 2015
                    if '2015' in df.columns and 'all-renewables' in data_2015:
                        total_2015_monthly = pd.to_numeric(month_row['2015'].iloc[0], errors='coerce')
                        if not pd.isna(total_2015_monthly):
                            data_2015['all-non-renewables'] = total_2015_monthly - data_2015['all-renewables']
                            data_2015['total-generation'] = total_2015_monthly
                    
                    # 2025
                    if '2025' in df.columns and 'all-renewables' in data_2025:
                        total_2025_monthly = pd.to_numeric(month_row['2025'].iloc[0], errors='coerce')
                        if not pd.isna(total_2025_monthly):
                            data_2025['all-non-renewables'] = total_2025_monthly - data_2025['all-renewables']
                            data_2025['total-generation'] = total_2025_monthly
                    
                    # 2024
                    if '2024' in df.columns and 'all-renewables' in data_2024:
                        total_2024_monthly = pd.to_numeric(month_row['2024'].iloc[0], errors='coerce')
                        if not pd.isna(total_2024_monthly):
                            data_2024['all-non-renewables'] = total_2024_monthly - data_2024['all-renewables']
                            data_2024['total-generation'] = total_2024_monthly
            except:
                pass
        
        # Derived baselines, same formulas as everywhere else. Missing nuclear or
        # biomass counts as 0, as long as the renewables baseline exists.
        for baseline in (data_2015, data_2025, data_2024):
            if 'all-renewables' in baseline:
                baseline['all-low-emission'] = max(
                    0, baseline['all-renewables'] + baseline.get('nuclear', 0) - baseline.get('biomass', 0))
            if 'all-non-renewables' in baseline:
                baseline['all-high-emission'] = max(
                    0, baseline['all-non-renewables'] - baseline.get('nuclear', 0) + baseline.get('biomass', 0))
        
        print(f"  ✓ Loaded baselines: 2015={len(data_2015)}, 2025={len(data_2025)}, 2024={len(data_2024)} sources")
        
        # Prepare data rows - ONLY columns that intraday owns (B-E, K-L)
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M UTC')
        
        # First, update column A (Source names) if needed
        source_names = []
        for source in source_order:
            display_name = DERIVED_SHEET_NAMES.get(source) or DISPLAY_NAMES.get(source, source.title())
            source_names.append([display_name])
        
        sheet_title = 'Summary Table Data'
        batch_data = [{'range': f"'{sheet_title}'!A2:A{last_row}", 'values': source_names}]
        
        # Now update columns B-E (Yesterday, Last Week) and K-L, O-P, S-T (all change columns)
        data_updates_be = []    # Columns B-E
        data_updates_klops = [] # Columns K-L, O-P, S-T (6 columns)
        
        for source in source_order:
            if source not in yesterday_totals or source not in week_totals:
                data_updates_be.append(['', '', '', ''])
                data_updates_klops.append(['', '', '', '', '', ''])
                continue
            
            # Columns B-E (Yesterday & Last Week)
            row_be = [
                f"{yesterday_totals[source]['gwh']:.1f}",      # B: Yesterday_GWh
                f"{yesterday_totals[source]['percentage']:.2f}",  # C: Yesterday_%
                f"{week_totals[source]['gwh']:.1f}",           # D: LastWeek_GWh
                f"{week_totals[source]['percentage']:.2f}"     # E: LastWeek_%
            ]
            data_updates_be.append(row_be)
            
            # Initialize all change values
            yesterday_change_2015 = ''
            lastweek_change_2015 = ''
            yesterday_change_2025 = ''
            lastweek_change_2025 = ''
            yesterday_change_2024 = ''
            lastweek_change_2024 = ''
            
            yesterday_gwh = yesterday_totals[source]['gwh']
            lastweek_gwh = week_totals[source]['gwh']
            
            # Calculate change from 2015 (columns K-L)
            if source in data_2015 and data_2015[source] > 0:
                monthly_total_2015 = data_2015[source]
                days_in_month = calendar.monthrange(2015, baseline_month)[1]
                
                # Yesterday change
                baseline_yesterday = (monthly_total_2015 / days_in_month) * 1
                change_y = (yesterday_gwh - baseline_yesterday) / baseline_yesterday * 100
                yesterday_change_2015 = format_change_percentage(change_y)
                
                # Last week change
                baseline_week = (monthly_total_2015 / days_in_month) * 7
                change_w = (lastweek_gwh - baseline_week) / baseline_week * 100
                lastweek_change_2015 = format_change_percentage(change_w)
            
            # Calculate change from 2025 (columns O-P)
            if source in data_2025 and data_2025[source] > 0:
                monthly_total_2025 = data_2025[source]
                days_in_month = calendar.monthrange(2025, baseline_month)[1]
                
                # Yesterday change
                baseline_yesterday = (monthly_total_2025 / days_in_month) * 1
                change_y = (yesterday_gwh - baseline_yesterday) / baseline_yesterday * 100
                yesterday_change_2025 = format_change_percentage(change_y)
                
                # Last week change
                baseline_week = (monthly_total_2025 / days_in_month) * 7
                change_w = (lastweek_gwh - baseline_week) / baseline_week * 100
                lastweek_change_2025 = format_change_percentage(change_w)
            
            # Calculate change from 2024 (columns S-T)
            if source in data_2024 and data_2024[source] > 0:
                monthly_total_2024 = data_2024[source]
                days_in_month = calendar.monthrange(2024, baseline_month)[1]
                
                # Yesterday change
                baseline_yesterday = (monthly_total_2024 / days_in_month) * 1
                change_y = (yesterday_gwh - baseline_yesterday) / baseline_yesterday * 100
                yesterday_change_2024 = format_change_percentage(change_y)
                
                # Last week change
                baseline_week = (monthly_total_2024 / days_in_month) * 7
                change_w = (lastweek_gwh - baseline_week) / baseline_week * 100
                lastweek_change_2024 = format_change_percentage(change_w)
            
            # Build row with all 6 change columns: K, L, O, P, S, T
            row_klops = [
                yesterday_change_2015, lastweek_change_2015,  # K, L
                yesterday_change_2025, lastweek_change_2025,  # O, P
                yesterday_change_2024, lastweek_change_2024   # S, T
            ]
            data_updates_klops.append(row_klops)
        
        # Update columns B-E (preserves F-I for monthly script)
        if data_updates_be:
            batch_data.append({'range': f"'{sheet_title}'!B2:E{last_row}", 'values': data_updates_be})
        
        # Update columns K-L, O-P, S-T (all intraday change columns)
        if data_updates_klops:
            # Non-contiguous ranges: K-L, then O-P, then S-T (all sent in the same request)
            data_kl = [[row[0], row[1]] for row in data_updates_klops]  # K, L
            data_op = [[row[2], row[3]] for row in data_updates_klops]  # O, P
            data_st = [[row[4], row[5]] for row in data_updates_klops]  # S, T
            batch_data.append({'range': f"'{sheet_title}'!K2:L{last_row}", 'values': data_kl})
            batch_data.append({'range': f"'{sheet_title}'!O2:P{last_row}", 'values': data_op})
            batch_data.append({'range': f"'{sheet_title}'!S2:T{last_row}", 'values': data_st})
            
            # Update timestamp in column J
            timestamp_updates = [[timestamp]] * len(source_order)
            batch_data.append({'range': f"'{sheet_title}'!J2:J{last_row}", 'values': timestamp_updates})
            
            # All values in ONE request (RAW, like worksheet.update did)
            gc.http_client.values_batch_update(spreadsheet_id, {'valueInputOption': 'RAW', 'data': batch_data})
            
            if daily_check:
                # Bold rows (aggregates): the same rows every time, so once a day, in one request
                # (before: 12 requests per country per run)
                first_derived = last_row - len(DERIVED_SHEET_NAMES) + 1
                bold = {'textFormat': {'bold': True}}
                worksheet.batch_format([
                    {'range': 'A2:E2', 'format': bold},   # All Renewables
                    {'range': 'J2:L2', 'format': bold},
                    {'range': 'O2:P2', 'format': bold},
                    {'range': 'S2:T2', 'format': bold},
                    {'range': 'A8:E8', 'format': bold},   # All Non-Renewables
                    {'range': 'J8:L8', 'format': bold},
                    {'range': 'O8:P8', 'format': bold},
                    {'range': 'S8:T8', 'format': bold},
                    # The three derived rows are aggregates too
                    {'range': f'A{first_derived}:E{last_row}', 'format': bold},
                    {'range': f'J{first_derived}:L{last_row}', 'format': bold},
                    {'range': f'O{first_derived}:P{last_row}', 'format': bold},
                    {'range': f'S{first_derived}:T{last_row}', 'format': bold},
                ])
                save_sheet_state(country_code, sheet_checked=today_str)
            
            print(f"✓ Updated {len(source_order)} sources with yesterday/last week data")
            print(f"   Columns updated: B-E (values), K-L (vs 2015), O-P (vs 2025), S-T (vs 2024)")
            print(f"   Historical data (columns F-I, M-N, Q-R, U-V) preserved for monthly script!")
            print(f"   Worksheet: https://docs.google.com/spreadsheets/d/{spreadsheet_id}")
            print(f"   Sheets requests so far this run: {SHEETS_STATS['reads']} reads, {SHEETS_STATS['writes']} writes")
        else:
            print("⚠ No data to update")
    
    except Exception as e:
        print(f"✗ Error updating Google Sheets: {e}")
        import traceback
        traceback.print_exc()
        if not daily_check:
            # the spreadsheet may have moved or changed since the last full check
            save_sheet_state(country_code, sheet_checked='')

# ============================================================================
# GOOGLE DRIVE UPLOADS: one client, folders and files looked up once per run
# ============================================================================
# Before: every image built a new Drive client (a fresh login), looked up its three folders and its own file
# by name, uploaded, then checked and re-wrote the sharing permission: 7 requests plus a login for one upload.
# Now the client is built once per thread, each folder is resolved once, each folder's files are listed once,
# and sharing is set only on files that were just created. The usual image costs one request: the upload.
DRIVE_RETRIES = 3     # googleapiclient retries rate-limit, server and connection errors with growing waits
_DRIVE_LOCK = threading.RLock()
_DRIVE_LOCAL = threading.local()
_DRIVE_CACHE = {'folders': {}, 'files': {}}   # (name, parent id) -> folder id ; folder id -> {file name: file id}
DRIVE_STATS = {'uploads': 0, 'creates': 0, 'lookups': 0, 'permissions': 0, 'clients': 0, 'fallbacks': 0}


def get_drive_service():
    """The Drive client of the current thread, built once (None if the credentials are not set)."""
    service = getattr(_DRIVE_LOCAL, 'service', None)
    if service is None:
        google_creds_json = os.getenv('GOOGLE_CREDENTIALS_JSON')
        if not google_creds_json:
            return None
        credentials = ServiceAccountCredentials.from_service_account_info(
            json.loads(google_creds_json),
            scopes=['https://www.googleapis.com/auth/drive.file']
        )
        service = build('drive', 'v3', credentials=credentials)
        _DRIVE_LOCAL.service = service
        DRIVE_STATS['clients'] += 1
    return service


def reset_drive_cache():
    """Forget the remembered folders and files (used when something we remembered no longer exists)."""
    with _DRIVE_LOCK:
        _DRIVE_CACHE['folders'].clear()
        _DRIVE_CACHE['files'].clear()


def get_or_create_drive_folder(service, folder_name, parent_id=None):
    """
    Get or create a folder in Google Drive (looked up once per run, then remembered)
    Returns folder ID
    """
    key = (folder_name, parent_id)
    with _DRIVE_LOCK:
        if key in _DRIVE_CACHE['folders']:
            return _DRIVE_CACHE['folders'][key]
        
        # Search for existing folder
        query = f"name='{folder_name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
        if parent_id:
            query += f" and '{parent_id}' in parents"
        
        results = service.files().list(
            q=query,
            spaces='drive',
            fields='files(id, name)'
        ).execute(num_retries=DRIVE_RETRIES)
        DRIVE_STATS['lookups'] += 1
        
        folders = results.get('files', [])
        
        if folders:
            folder_id = folders[0]['id']
        else:
            # Create folder if it doesn't exist
            file_metadata = {
                'name': folder_name,
                'mimeType': 'application/vnd.google-apps.folder'
            }
            if parent_id:
                file_metadata['parents'] = [parent_id]
            
            folder = service.files().create(body=file_metadata, fields='id').execute(num_retries=DRIVE_RETRIES)
            folder_id = folder.get('id')
            print(f"  Created Drive folder: {folder_name}")
        
        _DRIVE_CACHE['folders'][key] = folder_id
        return folder_id


def drive_folder_files(service, folder_id):
    """{file name: file id} of a Drive folder. Listed once per run (before: one lookup per image)."""
    with _DRIVE_LOCK:
        files = _DRIVE_CACHE['files'].get(folder_id)
        if files is None:
            print(f"  📁 Folder: https://drive.google.com/drive/folders/{folder_id}")
            files = {}
            page_token = None
            while True:
                result = service.files().list(
                    q=f"'{folder_id}' in parents and trashed=false",
                    spaces='drive',
                    fields='nextPageToken, files(id, name)',
                    pageSize=1000,
                    pageToken=page_token
                ).execute(num_retries=DRIVE_RETRIES)
                DRIVE_STATS['lookups'] += 1
                for f in result.get('files', []):
                    files.setdefault(f['name'], f['id'])
                page_token = result.get('nextPageToken')
                if not page_token:
                    break
            _DRIVE_CACHE['files'][folder_id] = files
        return files


def print_drive_summary():
    st = DRIVE_STATS
    print(f"📊 Google Drive requests this run: {st['uploads']} uploads ({st['creates']} new files), "
          f"{st['lookups']} folder/file lookups, {st['permissions']} sharing changes, "
          f"{st['clients']} client(s), {st['fallbacks']} fallbacks")


def _upload_image_to_drive(file_path, country, subfolder, warn_missing_credentials=False):
    """Upload a plot to EU-Electricity-Plots/[Country]/[subfolder]/ (update it if it exists).
    Returns: Drive file ID or None if failed"""
    if not GDRIVE_AVAILABLE:
        return None
    filename = os.path.basename(file_path)
    for attempt in (1, 2):
        try:
            service = get_drive_service()
            if service is None:
                if warn_missing_credentials:
                    print("  ⚠ GOOGLE_CREDENTIALS_JSON not set")
                return None
            
            # Folder structure: EU-Electricity-Plots/[Country]/[subfolder]/
            root_folder_id = get_or_create_drive_folder(service, 'EU-Electricity-Plots')
            country_folder_id = get_or_create_drive_folder(service, country, root_folder_id)
            folder_id = get_or_create_drive_folder(service, subfolder, country_folder_id)
            
            # Files already in the folder (listed once per run)
            known_files = drive_folder_files(service, folder_id)
            file_id = known_files.get(filename)
            media = MediaFileUpload(file_path, mimetype='image/png')
            
            if file_id:
                # Update existing file (it was shared when it was created)
                service.files().update(fileId=file_id, media_body=media).execute(num_retries=DRIVE_RETRIES)
                DRIVE_STATS['uploads'] += 1
                return file_id
            
            # Create new file
            file = service.files().create(
                body={'name': filename, 'parents': [folder_id]},
                media_body=media,
                fields='id'
            ).execute(num_retries=DRIVE_RETRIES)
            file_id = file.get('id')
            known_files[filename] = file_id
            DRIVE_STATS['uploads'] += 1
            DRIVE_STATS['creates'] += 1
            
            # Set permissions to "Anyone with the link can view" (only needed for a new file)
            try:
                service.permissions().create(
                    fileId=file_id,
                    body={'type': 'anyone', 'role': 'reader'}
                ).execute(num_retries=DRIVE_RETRIES)
                DRIVE_STATS['permissions'] += 1
            except Exception as e:
                print(f"  ⚠ Warning: Could not set permissions on {filename}: {e}")
            
            return file_id
        
        except HttpError as e:
            if e.resp.status == 404 and attempt == 1:
                # A folder or file we remembered no longer exists: forget everything we remembered, look again
                DRIVE_STATS['fallbacks'] += 1
                reset_drive_cache()
                continue
            print(f"  ⚠ Drive upload failed for {filename}: {e}")
            return None
        except Exception as e:
            if attempt == 1:
                # The connection may have dropped since this client was last used: fresh client, once more
                DRIVE_STATS['fallbacks'] += 1
                _DRIVE_LOCAL.service = None
                continue
            print(f"  ⚠ Drive upload failed for {filename}: {e}")
            return None
    return None


def upload_plot_to_drive(file_path, country='EU'):
    """
    Upload a plot to Google Drive with geography-first structure
    Structure: EU-Electricity-Plots/[Country]/Intraday/[plot].png
    
    Returns: Drive file ID or None if failed
    """
    return _upload_image_to_drive(file_path, country, 'Intraday')


def create_time_axis():
    """
    Create time axis for 15-minute bins
    """
    times = []
    for hour in range(24):
        for minute in [0, 15, 30, 45]:
            times.append(f"{hour:02d}:{minute:02d}")
    return times


def generate_yesterday_plots(corrected_data, country_code='EU'):
    """
    Generate two yesterday plots (absolute and percentage) showing all 10 sources
    
    Args:
        corrected_data: Dictionary containing yesterday_projected data for all sources
        country_code: Country code (EU, DE, ES, etc.)
    
    Returns:
        tuple: (percentage_file, absolute_file) paths or (None, None) if failed
    """
    import os
    from datetime import datetime, timedelta
    
    # Check if we have yesterday_projected data
    if 'yesterday_projected' not in corrected_data:
        print("  ⚠ No yesterday_projected data available")
        print(f"  Available keys in corrected_data: {list(corrected_data.keys())}")
        return None, None
    
    yesterday_data = corrected_data['yesterday_projected']
    
    # Debug: Show what's actually in yesterday_data
    print(f"  📊 yesterday_projected keys: {list(yesterday_data.keys())}")
    
    # Access atomic_sources (nested structure)
    if 'atomic_sources' not in yesterday_data:
        print("  ⚠ No atomic_sources in yesterday_projected")
        return None, None
    
    atomic_sources = yesterday_data['atomic_sources']
    print(f"  📊 atomic_sources keys: {list(atomic_sources.keys())}")
    
    # Get yesterday's date for title
    yesterday_date = (datetime.now() - timedelta(days=1)).strftime('%d %B %Y')
    
    # Define the 10 sources in the order we want to plot them (MUST match intraday script)
    source_list = [
        'solar', 'wind', 'hydro', 'biomass', 'geothermal',
        'gas', 'coal', 'nuclear', 'oil', 'waste'
    ]

    country_name = COUNTRY_DISPLAY_NAMES.get(country_code, country_code)
    
    def load_flag(fig, country_code):
        """Load real flag PNG or fall back to placeholder"""
        import os
        from matplotlib import image as mpimg
        
        flag_path = f'flags/{country_code}.png'
        
        if os.path.exists(flag_path):
            try:
                ax_flag = fig.add_axes([0.06, 0.905, 0.09, 0.06])
                flag_img = mpimg.imread(flag_path)
                ax_flag.imshow(flag_img, aspect='auto')
                ax_flag.axis('off')
                ax_flag.set_zorder(10)  # Put flag axes on top of everything
                return ax_flag
            except:
                pass
        
        # Fallback: colored rectangle with country code
        ax_flag = fig.add_axes([0.06, 0.905, 0.09, 0.06])
        colors_map = {
            'EU': '#003399', 'DE': '#000000', 'ES': '#AA151B',
            'FR': '#0055A4', 'MD': '#0046AE',
        }
        bg_color = colors_map.get(country_code, '#4A90E2')
        ax_flag.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=bg_color, 
                                        edgecolor='#CCCCCC', linewidth=2))
        ax_flag.text(0.5, 0.5, country_code, color='white', 
                    fontsize=14, fontweight='bold', ha='center', va='center')
        ax_flag.set_xlim(0, 1)
        ax_flag.set_ylim(0, 1)
        ax_flag.axis('off')
        return ax_flag
    
    # Create output directory
    os.makedirs('plots', exist_ok=True)
    
    # Extract data for each source (sum across countries for each timestamp)
    source_data = {}
    timestamps = None
    
    print(f"  🔍 Extracting data for {len(source_list)} sources...")
    for source_name in source_list:
        if source_name in atomic_sources:
            source_timestamps = atomic_sources[source_name]
            if source_timestamps:
                # Sum across countries for each timestamp
                time_series = []
                sorted_timestamps = sorted(source_timestamps.keys())
                
                for timestamp in sorted_timestamps:
                    country_values = source_timestamps[timestamp]
                    total = sum(country_values.values())
                    time_series.append(total)
                
                if time_series:
                    source_data[source_name] = np.array(time_series)
                    if timestamps is None:
                        timestamps = sorted_timestamps
                    print(f"    ✓ {source_name}: {len(time_series)} data points")
                else:
                    print(f"    ⚠ {source_name}: no valid timestamps")
            else:
                print(f"    ⚠ {source_name}: empty data")
        else:
            print(f"    ✗ {source_name}: not found in atomic_sources")
    
    if not source_data or timestamps is None:
        print("  ⚠ No valid source data for yesterday")
        print(f"  Sources found: {list(source_data.keys())}")
        return None, None
    
    # Create x-axis values (0-95 for 96 timestamps)
    x_values = np.arange(len(timestamps))
    
    # Create time labels and tick positions (matching intraday script)
    time_labels = create_time_axis()  # 96 labels: 00:00, 00:15, ..., 23:45
    tick_positions = list(range(0, len(time_labels), 16))  # Every 4 hours (16 * 15min = 4h)
    tick_positions.append(len(time_labels))  # Add position for 24:00
    tick_labels_axis = [time_labels[i] if i < len(time_labels) else '' for i in tick_positions[:-1]]
    tick_labels_axis.append('24:00')
    
    # Calculate total generation for percentage calculation
    total_gen = np.zeros(len(x_values))
    for source_name, data in source_data.items():
        if len(data) == len(x_values):
            total_gen += data
    
    # Prevent division by zero
    total_gen = np.where(total_gen == 0, 1, total_gen)
    
    print(f"\n📊 Generating yesterday plots for {country_code}...")
    
    # ========== PLOT 1: PERCENTAGE ==========
    fig1 = plt.figure(figsize=(12, 12))

    from matplotlib.patches import Rectangle

    # After creating your axis (ax), before plotting data:
    # Add rectangle: (x, y, width, height) in axis coordinates
    banner = Rectangle(
        (0, 0.86),           # Bottom-left corner (x, y) - starts at 87% height
        1.0,                 # Width: full width of plot (0 to 1)
        0.14,                # Height: 14% of plot height
        transform=fig1.transFigure,  # Use axis coordinates (0-1 range)
        facecolor='#EBEBEB',   #
        edgecolor='none',
        zorder=0,            # Behind everything
    )
    fig1.patches.append(banner)  # Add to figure, not axis

    plt.subplots_adjust(left=0.15, right=0.94, top=0.83, bottom=0.25)
    ax1 = fig1.add_subplot(111)
    
    # Plot each source with z-order (higher = on top)
    lines_pct = []
    labels_pct = []
    max_pct_value = 0
    
    # Z-order mapping (top to bottom)
    zorder_map = {
        'solar': 10, 'wind': 9, 'hydro': 8, 'nuclear': 7, 'gas': 6,
        'coal': 5, 'biomass': 4, 'geothermal': 3, 'oil': 2, 'waste': 1
    }
    
    for source_name in source_list:
        if source_name in source_data:
            data = source_data[source_name]
            if len(data) == len(x_values):
                pct_data = (data / total_gen) * 100
                max_pct_value = max(max_pct_value, np.max(pct_data))
                color = ENTSOE_COLORS.get(source_name, 'black')
                zorder = zorder_map.get(source_name, 0)
                line, = ax1.plot(x_values, pct_data, color=color, linewidth=6, 
                               label=source_name, zorder=zorder)
                lines_pct.append(line)
                labels_pct.append(source_name)
    
    # Formatting
    ax1.set_xlabel('Time of Day (Brussels)', fontsize=24, fontweight='bold', labelpad=10)
    ax1.set_ylabel('Electrical Power (%)', fontsize=24, fontweight='bold', labelpad=10)
    ax1.grid(True, linestyle='--', alpha=0.7, linewidth=1.5)
    ax1.set_xlim(0, len(time_labels))
    ax1.set_ylim(0, max_pct_value * 1.2)  # 20% margin
    
    # X-axis ticks
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels(tick_labels_axis)
    
    # Tick parameters
    ax1.tick_params(axis='both', labelsize=22, length=8, pad=8)
    
    # Title
    fig1.text(0.55, 0.965, 'Electricity Generation', 
              fontsize=36, fontweight='bold', ha='center', va='top')
    fig1.text(0.55, 0.91, f'{yesterday_date} · Fraction of Total', 
              fontsize=28, fontweight='normal', ha='center', va='top')
    
    # Flag
    load_flag(fig1, country_code)
    
    # Country name below flag
    fig1.text(0.105, 0.897, country_name, 
              fontsize=16, fontweight='normal', ha='center', va='top', color='#333')
    
    # Watermark and timestamp
    from datetime import datetime
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M UTC')
    fig1.text(0.15, 0.035, "eu-electricity.eu",
              ha='left', va='top', fontsize=12, color='#666', style='italic')
    fig1.text(0.94, 0.04, f"Generated: {timestamp}",
              ha='right', va='top', fontsize=12, color='#666', style='italic')
    
    # Legend: 4-column layout with custom reordering
    # Desired order:
    # Wind      | Hydro     | Solar      |
    # Biomass   | Geotherm  | [empty]    |
    # Nuclear   | Gas       | Coal       |
    # Waste     | Oil       | [empty]    |
    
    # Map source names to indices in lines_pct/labels_pct
    source_to_idx = {labels_pct[i]: i for i in range(len(labels_pct))}
    
    # Create reordered handles and labels
    empty = Rectangle((0, 0), 0, 0, fill=False, edgecolor='none', visible=False)
    
    reordered_handles = []
    reordered_labels = []
    
    # Row 1: Wind, Hydro, Solar
    for name in ['wind', 'hydro', 'solar']:
        if name in source_to_idx:
            idx = source_to_idx[name]
            reordered_handles.append(lines_pct[idx])
            reordered_labels.append(name.title())  # Display as title case
        else:
            reordered_handles.append(empty)
            reordered_labels.append('')
    
    # Row 2: Biomass, Geothermal, [empty]
    for name in ['biomass', 'geothermal']:
        if name in source_to_idx:
            idx = source_to_idx[name]
            reordered_handles.append(lines_pct[idx])
            reordered_labels.append(name.title())  # Display as title case
        else:
            reordered_handles.append(empty)
            reordered_labels.append('')
    reordered_handles.append(empty)
    reordered_labels.append('')
    
    # Row 3: Nuclear, Gas, Coal
    for name in ['nuclear', 'gas', 'coal']:
        if name in source_to_idx:
            idx = source_to_idx[name]
            reordered_handles.append(lines_pct[idx])
            reordered_labels.append(name.title())  # Display as title case
        else:
            reordered_handles.append(empty)
            reordered_labels.append('')
    
    # Row 4: Waste, Oil, [empty]
    for name in ['waste', 'oil']:
        if name in source_to_idx:
            idx = source_to_idx[name]
            reordered_handles.append(lines_pct[idx])
            reordered_labels.append(name.title())  # Display as title case
        else:
            reordered_handles.append(empty)
            reordered_labels.append('')
    reordered_handles.append(empty)
    reordered_labels.append('')
    
    # Add legend with 4-column layout matching trends
    ax1.legend(reordered_handles, reordered_labels,
              loc='upper left', 
              bbox_to_anchor=(0.2, 0.1625),
              bbox_transform=fig1.transFigure,
              ncol=4, 
              fontsize=18, 
              frameon=False)
    
    # Save percentage plot
    percentage_file = f'plots/{country_code}_yesterday_all_sources_percentage.png'
    fig1.savefig(percentage_file, dpi=150, facecolor='white')
    plt.close(fig1)
    print(f"  ✓ Saved: {percentage_file}")
    
    # ========== PLOT 2: ABSOLUTE (GW) ==========
    fig2 = plt.figure(figsize=(12, 12))

    from matplotlib.patches import Rectangle

    # After creating your axis (ax), before plotting data:
    # Add rectangle: (x, y, width, height) in axis coordinates
    banner = Rectangle(
        (0, 0.86),           # Bottom-left corner (x, y) - starts at 87% height
        1.0,                 # Width: full width of plot (0 to 1)
        0.14,                # Height: 14% of plot height
        transform=fig2.transFigure,  # Use axis coordinates (0-1 range)
        facecolor='#EBEBEB',   #
        edgecolor='none',
        zorder=0,            # Behind everything
    )
    fig2.patches.append(banner)  # Add to figure, not axis

    plt.subplots_adjust(left=0.15, right=0.94, top=0.83, bottom=0.25)
    ax2 = fig2.add_subplot(111)
    
    # Plot each source with z-order (higher = on top)
    lines_abs = []
    labels_abs = []
    max_abs_value = 0
    
    for source_name in source_list:
        if source_name in source_data:
            data = source_data[source_name]
            if len(data) == len(x_values):
                gw_data = data / 1000  # Convert MW to GW
                max_abs_value = max(max_abs_value, np.max(gw_data))
                color = ENTSOE_COLORS.get(source_name, 'black')
                zorder = zorder_map.get(source_name, 0)
                line, = ax2.plot(x_values, gw_data, color=color, linewidth=6, 
                               label=source_name, zorder=zorder)
                lines_abs.append(line)
                labels_abs.append(source_name)
    
    # Formatting
    ax2.set_xlabel('Time of Day (Brussels)', fontsize=24, fontweight='bold', labelpad=10)
    ax2.set_ylabel('Electrical Power (GW)', fontsize=24, fontweight='bold', labelpad=10)
    ax2.grid(True, linestyle='--', alpha=0.7, linewidth=1.5)
    ax2.set_xlim(0, len(time_labels))
    ax2.set_ylim(0, max_abs_value * 1.2)  # 20% margin
    
    # X-axis ticks
    ax2.set_xticks(tick_positions)
    ax2.set_xticklabels(tick_labels_axis)
    
    # Tick parameters
    ax2.tick_params(axis='both', labelsize=22, length=8, pad=8)
    
    # Title
    fig2.text(0.55, 0.965, 'Electricity Generation', 
              fontsize=36, fontweight='bold', ha='center', va='top')
    fig2.text(0.55, 0.91, f'{yesterday_date} · Absolute Values', 
              fontsize=28, fontweight='normal', ha='center', va='top')
    
    # Flag
    load_flag(fig2, country_code)
    
    # Country name below flag
    fig2.text(0.105, 0.897, country_name, 
              fontsize=16, fontweight='normal', ha='center', va='top', color='#333')
    
    # Watermark and timestamp
    fig2.text(0.15, 0.035, "eu-electricity.eu",
              ha='left', va='top', fontsize=12, color='#666', style='italic')
    fig2.text(0.94, 0.04, f"Generated: {timestamp}",
              ha='right', va='top', fontsize=12, color='#666', style='italic')
    
    # Legend: same reordering as percentage plot
    source_to_idx_abs = {labels_abs[i]: i for i in range(len(labels_abs))}
    
    reordered_handles_abs = []
    reordered_labels_abs = []
    
    # Row 1: Wind, Hydro, Solar
    for name in ['wind', 'hydro', 'solar']:
        if name in source_to_idx_abs:
            idx = source_to_idx_abs[name]
            reordered_handles_abs.append(lines_abs[idx])
            reordered_labels_abs.append(name.title())  # Display as title case
        else:
            reordered_handles_abs.append(empty)
            reordered_labels_abs.append('')
    
    # Row 2: Biomass, Geothermal, [empty]
    for name in ['biomass', 'geothermal']:
        if name in source_to_idx_abs:
            idx = source_to_idx_abs[name]
            reordered_handles_abs.append(lines_abs[idx])
            reordered_labels_abs.append(name.title())  # Display as title case
        else:
            reordered_handles_abs.append(empty)
            reordered_labels_abs.append('')
    reordered_handles_abs.append(empty)
    reordered_labels_abs.append('')
    
    # Row 3: Nuclear, Gas, Coal
    for name in ['nuclear', 'gas', 'coal']:
        if name in source_to_idx_abs:
            idx = source_to_idx_abs[name]
            reordered_handles_abs.append(lines_abs[idx])
            reordered_labels_abs.append(name.title())  # Display as title case
        else:
            reordered_handles_abs.append(empty)
            reordered_labels_abs.append('')
    
    # Row 4: Waste, Oil, [empty]
    for name in ['waste', 'oil']:
        if name in source_to_idx_abs:
            idx = source_to_idx_abs[name]
            reordered_handles_abs.append(lines_abs[idx])
            reordered_labels_abs.append(name.title())  # Display as title case
        else:
            reordered_handles_abs.append(empty)
            reordered_labels_abs.append('')
    reordered_handles_abs.append(empty)
    reordered_labels_abs.append('')
    
    # Add legend with 4-column layout matching trends
    ax2.legend(reordered_handles_abs, reordered_labels_abs,
              loc='upper left', 
              bbox_to_anchor=(0.2, 0.1625),
              bbox_transform=fig2.transFigure,
              ncol=4, 
              fontsize=18, 
              frameon=False)
    
    # Save absolute plot
    absolute_file = f'plots/{country_code}_yesterday_all_sources_absolute.png'
    fig2.savefig(absolute_file, dpi=150, facecolor='white')
    plt.close(fig2)
    print(f"  ✓ Saved: {absolute_file}")
    
    return percentage_file, absolute_file


def upload_yesterday_plot_to_drive(file_path, country='EU'):
    """
    Upload yesterday plot to Google Drive
    Structure: EU-Electricity-Plots/[Country]/Yesterday/[plot].png
    
    Returns: Drive file ID or None if failed
    """
    return _upload_image_to_drive(file_path, country, 'Yesterday', warn_missing_credentials=True)


def generate_yesterday_aggregates_plots(corrected_data, country_code='EU'):
    """
    Generate two yesterday plots (absolute and percentage) showing only aggregates:
    - Renewables and Non-Renewables (split by source type)
    - Low Emission and High Emission (split by lifecycle emissions)
    - Total Generation
    
    Args:
        corrected_data: Dictionary containing yesterday_projected data
        country_code: Country code (EU, DE, ES, etc.)
    
    Returns:
        tuple: (percentage_file, absolute_file) paths or (None, None) if failed
    """
    import os
    from datetime import datetime, timedelta
    
    # Check if we have yesterday_projected data
    if 'yesterday_projected' not in corrected_data:
        print("  ⚠ No yesterday_projected data available")
        return None, None
    
    yesterday_data = corrected_data['yesterday_projected']
    
    # Get yesterday's date for title
    yesterday_date = (datetime.now() - timedelta(days=1)).strftime('%d %B %Y')
    
    # Aggregates are at top level of yesterday_projected
    aggregate_names = ['all-renewables', 'all-non-renewables',
                       'all-low-emission', 'all-high-emission', 'total-generation']
    
    # Only these two add up to total generation. The percentage denominator
    # below must be built from exactly these, NOT from every series in
    # aggregate_data, or the other three would be double counted.
    BASE_AGGREGATES = ['all-renewables', 'all-non-renewables']
    
    # Draw order, bottom to top (z-order follows list position)
    plot_order = ['total-generation', 'all-non-renewables', 'all-renewables',
                  'all-high-emission', 'all-low-emission']
    # Legend order: the two pairs as columns, Total last
    legend_order = ['all-renewables', 'all-non-renewables',
                    'all-low-emission', 'all-high-emission', 'total-generation']
    
    country_name = COUNTRY_DISPLAY_NAMES.get(country_code, country_code)
    
    def load_flag(fig, country_code):
        """Load real flag PNG or fall back to placeholder"""
        import os
        from matplotlib import image as mpimg
        
        flag_path = f'flags/{country_code}.png'
        
        if os.path.exists(flag_path):
            try:
                ax_flag = fig.add_axes([0.06, 0.905, 0.09, 0.06])
                flag_img = mpimg.imread(flag_path)
                ax_flag.imshow(flag_img, aspect='auto')
                ax_flag.axis('off')
                ax_flag.set_zorder(10)  # Put flag axes on top of everything
                return ax_flag
            except:
                pass
        
        # Fallback: colored rectangle with country code
        ax_flag = fig.add_axes([0.06, 0.905, 0.09, 0.06])
        colors_map = {
            'EU': '#003399', 'DE': '#000000', 'ES': '#AA151B',
            'FR': '#0055A4', 'MD': '#0046AE',
        }
        bg_color = colors_map.get(country_code, '#4A90E2')
        ax_flag.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=bg_color, 
                                        edgecolor='#CCCCCC', linewidth=2))
        ax_flag.text(0.5, 0.5, country_code, color='white', 
                    fontsize=14, fontweight='bold', ha='center', va='center')
        ax_flag.set_xlim(0, 1)
        ax_flag.set_ylim(0, 1)
        ax_flag.axis('off')
        return ax_flag
    
    # Create output directory
    os.makedirs('plots', exist_ok=True)
    
    # Extract aggregate data (sum across countries for each timestamp)
    aggregate_data = {}
    timestamps = None
    
    print(f"  🔍 Extracting aggregate data...")
    for agg_name in aggregate_names:
        if agg_name in yesterday_data:
            agg_timestamps = yesterday_data[agg_name]
            if agg_timestamps:
                # Sum across countries for each timestamp
                time_series = []
                sorted_timestamps = sorted(agg_timestamps.keys())
                
                for timestamp in sorted_timestamps:
                    country_values = agg_timestamps[timestamp]
                    total = sum(country_values.values())
                    time_series.append(total)
                
                if time_series:
                    aggregate_data[agg_name] = np.array(time_series)
                    if timestamps is None:
                        timestamps = sorted_timestamps
                    print(f"    ✓ {agg_name}: {len(time_series)} data points")
            else:
                print(f"    ⚠ {agg_name}: empty data")
        else:
            print(f"    ✗ {agg_name}: not found in yesterday_projected")
    
    if not aggregate_data or timestamps is None:
        print("  ⚠ No valid aggregate data for yesterday")
        return None, None
    
    # Create x-axis values (0-95 for 96 timestamps)
    x_values = np.arange(len(timestamps))
    
    # Create time labels and tick positions (matching intraday script)
    time_labels = create_time_axis()  # 96 labels: 00:00, 00:15, ..., 23:45
    tick_positions = list(range(0, len(time_labels), 16))  # Every 4 hours
    tick_positions.append(len(time_labels))  # Add position for 24:00
    tick_labels_axis = [time_labels[i] if i < len(time_labels) else '' for i in tick_positions[:-1]]
    tick_labels_axis.append('24:00')
    
    # Calculate total generation for percentage calculation
    total_gen = np.zeros(len(x_values))
    for agg_name in BASE_AGGREGATES:
        data = aggregate_data.get(agg_name)
        if data is not None and len(data) == len(x_values):
            total_gen += data
    
    # Prevent division by zero
    total_gen = np.where(total_gen == 0, 1, total_gen)
    
    print(f"\n📊 Generating yesterday aggregates plots for {country_code}...")
    
    # Display names for legend
    display_names = {
        'all-renewables': 'Renewables',
        'all-non-renewables': 'Non-Renewables',
        'all-low-emission': 'Low Emission',
        'all-high-emission': 'High Emission',
        'total-generation': 'Total Generation'
    }
    
    def add_aggregates_legend(ax, fig):
        # 5 entries do not fit on one row, so use 3 columns in legend_order
        # (matplotlib fills columns top to bottom: Renewables / Non-Renewables,
        # then Low / High, then Total)
        by_label = dict(zip(*(reversed(ax.get_legend_handles_labels()))))
        handles = [by_label[display_names[a]] for a in legend_order
                   if display_names[a] in by_label]
        labels = [display_names[a] for a in legend_order
                  if display_names[a] in by_label]
        ax.legend(handles, labels,
                  loc='upper center',
                  bbox_to_anchor=(0.545, 0.15),
                  bbox_transform=fig.transFigure,
                  ncol=3,
                  fontsize=18,
                  frameon=False)
    
    # ========== PLOT 1: PERCENTAGE ==========
    fig1 = plt.figure(figsize=(12, 12))

    from matplotlib.patches import Rectangle

    # After creating your axis (ax), before plotting data:
    # Add rectangle: (x, y, width, height) in axis coordinates
    banner = Rectangle(
        (0, 0.86),           # Bottom-left corner (x, y) - starts at 87% height
        1.0,                 # Width: full width of plot (0 to 1)
        0.14,                # Height: 14% of plot height
        transform=fig1.transFigure,  # Use axis coordinates (0-1 range)
        facecolor='#EBEBEB',   #
        edgecolor='none',
        zorder=0,            # Behind everything
    )
    fig1.patches.append(banner)  # Add to figure, not axis
  
    plt.subplots_adjust(left=0.15, right=0.94, top=0.83, bottom=0.25)
    ax1 = fig1.add_subplot(111)
    
    # Plot each aggregate with z-order (renewables on top)
    max_pct_value = 0
    
    # Plot non-renewables first (below), then renewables (on top)
    for agg_name in plot_order:
        if agg_name in aggregate_data:
            data = aggregate_data[agg_name]
            if len(data) == len(x_values):
                pct_data = (data / total_gen) * 100
                max_pct_value = max(max_pct_value, np.max(pct_data))
                color = ENTSOE_COLORS.get(agg_name, 'black')
                zorder = plot_order.index(agg_name) + 2  # +2 keeps every line above the grid (z=1.5)
                ax1.plot(x_values, pct_data, color=color, linewidth=6, 
                        label=display_names[agg_name], zorder=zorder)
    
    # Formatting
    ax1.set_xlabel('Time of Day (Brussels)', fontsize=24, fontweight='bold', labelpad=10)
    ax1.set_ylabel('Electrical Power (%)', fontsize=24, fontweight='bold', labelpad=10)
    ax1.grid(True, linestyle='--', alpha=0.7, linewidth=1.5)
    ax1.set_xlim(0, len(time_labels))
    ax1.set_ylim(0, max_pct_value * 1.2)  # 20% margin
    
    # X-axis ticks
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels(tick_labels_axis)
    
    # Tick parameters
    ax1.tick_params(axis='both', labelsize=22, length=8, pad=8)
    
    # Title
    fig1.text(0.55, 0.965, 'Electricity Generation', 
              fontsize=36, fontweight='bold', ha='center', va='top')
    fig1.text(0.55, 0.91, f'{yesterday_date} · Fraction of Total',
              fontsize=28, fontweight='normal', ha='center', va='top')
    
    # Flag
    load_flag(fig1, country_code)
    
    # Country name below flag
    fig1.text(0.105, 0.897, country_name, 
              fontsize=16, fontweight='normal', ha='center', va='top', color='#333')
    
    # Watermark and timestamp
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M UTC')
    fig1.text(0.15, 0.035, "eu-electricity.eu",
              ha='left', va='top', fontsize=12, color='#666', style='italic')
    fig1.text(0.94, 0.04, f"Generated: {timestamp}",
              ha='right', va='top', fontsize=12, color='#666', style='italic')
    
    add_aggregates_legend(ax1, fig1)

    # Save percentage plot
    percentage_file = f'plots/{country_code}_yesterday_aggregates_percentage.png'
    fig1.savefig(percentage_file, dpi=150, facecolor='white')
    plt.close(fig1)
    print(f"  ✓ Saved: {percentage_file}")
    
    # ========== PLOT 2: ABSOLUTE (GW) ==========
    fig2 = plt.figure(figsize=(12, 12))

    from matplotlib.patches import Rectangle

    # After creating your axis (ax), before plotting data:
    # Add rectangle: (x, y, width, height) in axis coordinates
    banner = Rectangle(
        (0, 0.86),           # Bottom-left corner (x, y) - starts at 87% height
        1.0,                 # Width: full width of plot (0 to 1)
        0.14,                # Height: 14% of plot height
        transform=fig2.transFigure,  # Use axis coordinates (0-1 range)
        facecolor='#EBEBEB',   #
        edgecolor='none',
        zorder=0,            # Behind everything
    )
    fig2.patches.append(banner)  # Add to figure, not axis
  
    plt.subplots_adjust(left=0.15, right=0.94, top=0.83, bottom=0.25)
    ax2 = fig2.add_subplot(111)
    
    # Plot each aggregate
    max_abs_value = 0
    
    # Plot non-renewables first (below), then renewables (on top)
    for agg_name in plot_order:
        if agg_name in aggregate_data:
            data = aggregate_data[agg_name]
            if len(data) == len(x_values):
                gw_data = data / 1000  # Convert MW to GW
                max_abs_value = max(max_abs_value, np.max(gw_data))
                color = ENTSOE_COLORS.get(agg_name, 'black')
                zorder = plot_order.index(agg_name) + 2  # +2 keeps every line above the grid (z=1.5)
                ax2.plot(x_values, gw_data, color=color, linewidth=6, 
                        label=display_names[agg_name], zorder=zorder)
    
    # Formatting
    ax2.set_xlabel('Time of Day (Brussels)', fontsize=24, fontweight='bold', labelpad=10)
    ax2.set_ylabel('Electrical Power (GW)', fontsize=24, fontweight='bold', labelpad=10)
    ax2.grid(True, linestyle='--', alpha=0.7, linewidth=1.5)
    ax2.set_xlim(0, len(time_labels))
    ax2.set_ylim(0, max_abs_value * 1.2)  # 20% margin
    
    # X-axis ticks
    ax2.set_xticks(tick_positions)
    ax2.set_xticklabels(tick_labels_axis)
    
    # Tick parameters
    ax2.tick_params(axis='both', labelsize=22, length=8, pad=8)
    
    # Title
    fig2.text(0.55, 0.965, 'Electricity Generation', 
              fontsize=36, fontweight='bold', ha='center', va='top')
    fig2.text(0.55, 0.91, f'{yesterday_date} · Absolute Values', 
              fontsize=28, fontweight='normal', ha='center', va='top')
    
    # Flag
    load_flag(fig2, country_code)
    
    # Country name below flag
    fig2.text(0.105, 0.897, country_name, 
              fontsize=16, fontweight='normal', ha='center', va='top', color='#333')
    
    # Watermark and timestamp
    fig2.text(0.15, 0.035, "eu-electricity.eu",
              ha='left', va='top', fontsize=12, color='#666', style='italic')
    fig2.text(0.94, 0.04, f"Generated: {timestamp}",
              ha='right', va='top', fontsize=12, color='#666', style='italic')
    
    add_aggregates_legend(ax2, fig2)
    
    # Save absolute plot
    absolute_file = f'plots/{country_code}_yesterday_aggregates_absolute.png'
    fig2.savefig(absolute_file, dpi=150, facecolor='white')
    plt.close(fig2)
    print(f"  ✓ Saved: {absolute_file}")
    
    return percentage_file, absolute_file
  
def main():
    """
    Main function - orchestrates the 3 phases
    Generates ALL 15 plots by default, or single plot if --source specified
    """
    parser = argparse.ArgumentParser(description='EU Energy Intraday Analysis v2')
    parser.add_argument('--source', 
                       choices=ATOMIC_SOURCES + AGGREGATE_SOURCES + DERIVED_SOURCES,
                       help='Optional: Generate only this source (default: all sources)')
    
    args = parser.parse_args()
    
    if args.source:
        # Single source mode (for testing or backward compatibility)
        print("\n" + "=" * 80)
        print(f"{DISPLAY_NAMES[args.source].upper()} INTRADAY ANALYSIS")
        print("=" * 80)
    else:
        # Batch mode (default)
        print("\n" + "=" * 80)
        print("EU ENERGY INTRADAY ANALYSIS - BATCH MODE")
        print("Generating all 15 source plots from single data collection")
        print("=" * 80)
    
    # Get API key
    api_key = os.environ.get('ENTSOE_API_KEY')
    if not api_key:
        print("ERROR: ENTSOE_API_KEY environment variable not set!")
        sys.exit(1)
    
    try:
        # Phase 1: Collect all data ONCE (all 27 EU countries)
        print("\n⚡ OPTIMIZATION: Fetching all 27 EU countries ONCE for all target countries")
        raw_data_matrix, periods, fetch_time = collect_all_data(api_key)
        
        # Countries to process
        countries_to_process = ['EU'] + ENTSOE_COUNTRIES

        total_plots_generated = {}  # Track plots per country
        
        print(f"\n" + "=" * 80)
        print(f"PROCESSING {len(countries_to_process)} COUNTRIES: {', '.join(countries_to_process)}")
        print("=" * 80)
        
        for country_idx, country_code in enumerate(countries_to_process, 1):
            print(f"\n" + "=" * 80)
            print(f"PROCESSING {country_code} ({country_idx}/{len(countries_to_process)})")
            print("=" * 80)
            
            # Extract data for this country from raw data
            data_matrix = extract_country_from_raw_data(raw_data_matrix, country_code)
            
            # Phase 2: Apply projections and corrections for this country
            corrected_data = apply_projections_and_corrections(data_matrix)
            
            # Phase 3: Generate plots
            if args.source:
                # Single plot mode
                print("\n" + "=" * 80)
                print(f"PHASE 3: GENERATING {DISPLAY_NAMES[args.source].upper()} PLOTS")
                print("=" * 80)
                output_file_base = f'plots/{args.source.replace("-", "_")}_analysis.png'
                percentage_file, absolute_file = generate_plot_for_source(args.source, corrected_data, output_file_base, fetch_time=fetch_time, country_code=country_code)
                
                # Upload both to Google Drive (if plots were generated)
                if percentage_file and absolute_file:
                    print(f"\n📤 Uploading to Google Drive...")
                    perc_id = upload_plot_to_drive(percentage_file, country=country_code)
                    abs_id = upload_plot_to_drive(absolute_file, country=country_code)
                    if perc_id and abs_id:
                        total_plots_generated[country_code] = 1
                        print(f"  ✓ Uploaded both plots to {country_code}/Intraday/")
                else:
                    total_plots_generated[country_code] = 0
                    print(f"  ⚠ Skipping upload (no data for {args.source})")
            else:
                # Batch mode - generate all plots
                print("\n" + "=" * 80)
                print("PHASE 3: GENERATING ALL 15 PLOTS (30 files: percentage + absolute)")
                print("=" * 80)
                
                all_sources = ATOMIC_SOURCES + AGGREGATE_SOURCES + DERIVED_SOURCES
                drive_file_ids = {}
                plots_generated = 0  # Track successful plots
                
                # Generate individual source plots
                for i, source in enumerate(all_sources, 1):
                    print(f"\n[{i}/{len(all_sources)}] Processing {DISPLAY_NAMES[source]}...")
                    output_file_base = f'plots/{source.replace("-", "_")}_analysis.png'
                    percentage_file, absolute_file = generate_plot_for_source(source, corrected_data, output_file_base, fetch_time=fetch_time, country_code=country_code)
                    
                    # Upload both to Google Drive (only if plots were generated)
                    if percentage_file and absolute_file:
                        perc_id = upload_plot_to_drive(percentage_file, country=country_code)
                        abs_id = upload_plot_to_drive(absolute_file, country=country_code)
                        if perc_id and abs_id:
                            drive_file_ids[source] = {
                                'percentage': perc_id,
                                'absolute': abs_id
                            }
                            plots_generated += 1
                            print(f"  ✓ Uploaded both plots to Drive: {country_code}/Intraday/")
                    else:
                        print(f"  ⚠ Skipping upload for {source} (no data available)")
                
                total_plots_generated[country_code] = plots_generated
                
                # === GENERATE YESTERDAY ALL-SOURCES PLOTS ===
                print(f"\n" + "=" * 80)
                print(f"GENERATING YESTERDAY ALL-SOURCES PLOTS FOR {country_code}")
                print("=" * 80)
                yesterday_perc, yesterday_abs = generate_yesterday_plots(corrected_data, country_code=country_code)
                
                if yesterday_perc and yesterday_abs:
                    if GDRIVE_AVAILABLE:
                        print(f"  📤 Uploading yesterday plots to Drive...")
                        yesterday_perc_id = upload_yesterday_plot_to_drive(yesterday_perc, country=country_code)
                        yesterday_abs_id = upload_yesterday_plot_to_drive(yesterday_abs, country=country_code)
                        
                        if yesterday_perc_id and yesterday_abs_id:
                            # Store separately (not in drive_file_ids with individual sources)
                            drive_file_ids['__yesterday__'] = {
                                'percentage': yesterday_perc_id,
                                'absolute': yesterday_abs_id
                            }
                            print(f"  ✓ Uploaded yesterday plots to Drive: {country_code}/Yesterday/")
                        else:
                            print(f"  ⚠ Failed to upload yesterday plots to Drive")
                    else:
                        print(f"  ⚠ Drive upload not available")
                else:
                    print(f"  ⚠ Failed to generate yesterday plots")
                # === END YESTERDAY ALL-SOURCES PLOTS ===
                
                # === GENERATE YESTERDAY AGGREGATES PLOTS ===
                print(f"\n" + "=" * 80)
                print(f"GENERATING YESTERDAY AGGREGATES PLOTS FOR {country_code}")
                print("=" * 80)
                yesterday_agg_perc, yesterday_agg_abs = generate_yesterday_aggregates_plots(corrected_data, country_code=country_code)
                
                if yesterday_agg_perc and yesterday_agg_abs:
                    if GDRIVE_AVAILABLE:
                        print(f"  📤 Uploading yesterday aggregates plots to Drive...")
                        yesterday_agg_perc_id = upload_yesterday_plot_to_drive(yesterday_agg_perc, country=country_code)
                        yesterday_agg_abs_id = upload_yesterday_plot_to_drive(yesterday_agg_abs, country=country_code)
                        
                        if yesterday_agg_perc_id and yesterday_agg_abs_id:
                            drive_file_ids['__yesterday_aggregates__'] = {
                                'percentage': yesterday_agg_perc_id,
                                'absolute': yesterday_agg_abs_id
                            }
                            print(f"  ✓ Uploaded yesterday aggregates plots to Drive: {country_code}/Yesterday/")
                        else:
                            print(f"  ⚠ Failed to upload yesterday aggregates plots to Drive")
                    else:
                        print(f"  ⚠ Drive upload not available")
                else:
                    print(f"  ⚠ Failed to generate yesterday aggregates plots")
                # === END YESTERDAY AGGREGATES PLOTS ===
                
                # Save Drive file IDs to JSON
                if drive_file_ids:
                    print(f"\n📤 Saving Drive links for {len(drive_file_ids)} items...")
                    individual_sources = [k for k in drive_file_ids.keys() if not k.startswith('__')]
                    print(f"   Individual sources: {', '.join(individual_sources)}")
                    if '__yesterday__' in drive_file_ids:
                        print(f"   Yesterday: all_sources")
                    if '__yesterday_aggregates__' in drive_file_ids:
                        print(f"   Yesterday: aggregates")
                    
                    drive_links_file = 'plots/drive_links.json'
                    drive_links = {}
                    
                    # Load existing links
                    if os.path.exists(drive_links_file):
                        try:
                            with open(drive_links_file, 'r') as f:
                                drive_links = json.load(f)
                        except:
                            pass
                    
                    # PRESERVE existing Monthly/Trends data that intraday doesn't touch
                    preserved_sections = {}
                    if country_code in drive_links:
                        if 'Monthly' in drive_links[country_code]:
                            preserved_sections['Monthly'] = drive_links[country_code]['Monthly']
                        if 'Trends' in drive_links[country_code]:
                            preserved_sections['Trends'] = drive_links[country_code]['Trends']
                        if preserved_sections:
                            print(f"  💾 Preserving existing sections: {', '.join(preserved_sections.keys())}")
                    # Preserve top-level Maps section
                    preserved_maps = drive_links.get('Maps')
                    if preserved_maps:
                        print(f"  💾 Preserving top-level Maps section")
                    
                    # Initialize country structure
                    if country_code not in drive_links:
                        drive_links[country_code] = {}
                    if 'Intraday' not in drive_links[country_code]:
                        drive_links[country_code]['Intraday'] = {}
                    
                    # Random thumbnail size to bypass mobile browser cache
                    thumbnail_size = random.choice([1998, 1999, 2000, 2001, 2002])
                    print(f"  📐 Using thumbnail size: w{thumbnail_size} (cache-busting)")
                    
                    # Save individual source plots
                    for source, file_ids in drive_file_ids.items():
                        if source.startswith('__'):
                            continue  # Handle yesterday plots separately below
                        
                        drive_links[country_code]['Intraday'][source] = {
                            'percentage': {
                                'file_id': file_ids['percentage'],
                                'view_url': f'https://drive.google.com/file/d/{file_ids["percentage"]}/view',
                                'direct_url': f'https://drive.google.com/thumbnail?id={file_ids["percentage"]}&sz=w{thumbnail_size}'
                            },
                            'absolute': {
                                'file_id': file_ids['absolute'],
                                'view_url': f'https://drive.google.com/file/d/{file_ids["absolute"]}/view',
                                'direct_url': f'https://drive.google.com/thumbnail?id={file_ids["absolute"]}&sz=w{thumbnail_size}'
                            },
                            'updated': datetime.now().isoformat()
                        }
                    
                    # Save yesterday plots (separate section)
                    if '__yesterday__' in drive_file_ids or '__yesterday_aggregates__' in drive_file_ids:
                        if 'Yesterday' not in drive_links[country_code]:
                            drive_links[country_code]['Yesterday'] = {}
                    
                    # Save yesterday all-sources plots
                    if '__yesterday__' in drive_file_ids:
                        yesterday_ids = drive_file_ids['__yesterday__']
                        drive_links[country_code]['Yesterday']['all_sources'] = {
                            'percentage': {
                                'file_id': yesterday_ids['percentage'],
                                'view_url': f'https://drive.google.com/file/d/{yesterday_ids["percentage"]}/view',
                                'direct_url': f'https://drive.google.com/thumbnail?id={yesterday_ids["percentage"]}&sz=w{thumbnail_size}',
                                'updated': datetime.now().isoformat()
                            },
                            'absolute': {
                                'file_id': yesterday_ids['absolute'],
                                'view_url': f'https://drive.google.com/file/d/{yesterday_ids["absolute"]}/view',
                                'direct_url': f'https://drive.google.com/thumbnail?id={yesterday_ids["absolute"]}&sz=w{thumbnail_size}',
                                'updated': datetime.now().isoformat()
                            }
                        }
                    
                    # Save yesterday aggregates plots
                    if '__yesterday_aggregates__' in drive_file_ids:
                        yesterday_agg_ids = drive_file_ids['__yesterday_aggregates__']
                        drive_links[country_code]['Yesterday']['aggregates'] = {
                            'percentage': {
                                'file_id': yesterday_agg_ids['percentage'],
                                'view_url': f'https://drive.google.com/file/d/{yesterday_agg_ids["percentage"]}/view',
                                'direct_url': f'https://drive.google.com/thumbnail?id={yesterday_agg_ids["percentage"]}&sz=w{thumbnail_size}',
                                'updated': datetime.now().isoformat()
                            },
                            'absolute': {
                                'file_id': yesterday_agg_ids['absolute'],
                                'view_url': f'https://drive.google.com/file/d/{yesterday_agg_ids["absolute"]}/view',
                                'direct_url': f'https://drive.google.com/thumbnail?id={yesterday_agg_ids["absolute"]}&sz=w{thumbnail_size}',
                                'updated': datetime.now().isoformat()
                            }
                        }
                    
                    # RESTORE preserved Monthly/Trends sections before saving
                    if preserved_sections:
                        for section_name, section_data in preserved_sections.items():
                            drive_links[country_code][section_name] = section_data
                        print(f"  ✓ Restored preserved sections: {', '.join(preserved_sections.keys())}")
                    # Restore top-level Maps section
                    if preserved_maps:
                        drive_links['Maps'] = preserved_maps
                        print(f"  ✓ Restored top-level Maps section")
                    
                    # Save back to file (atomic write with validation)
                    drive_links_file_path = os.path.abspath(drive_links_file)
                    temp_file = drive_links_file + '.tmp'
                    
                    # Check if file exists and is writable
                    if os.path.exists(drive_links_file):
                        if not os.access(drive_links_file, os.W_OK):
                            print(f"  ⚠ Warning: {drive_links_file} exists but is not writable!")
                        else:
                            print(f"  Overwriting existing file: {drive_links_file}")
                    
                    try:
                        # Write to temporary file first
                        with open(temp_file, 'w') as f:
                            json.dump(drive_links, f, indent=2)
                        
                        # Validate the JSON by reading it back
                        with open(temp_file, 'r') as f:
                            content = f.read()
                            # Check for git conflict markers
                            if '<<<<<<< ' in content or '=======' in content or '>>>>>>> ' in content:
                                raise ValueError("Git conflict markers detected in JSON file!")
                            # Validate it's valid JSON and structure
                            saved_data = json.loads(content)
                        
                        # If validation passes, atomically replace the file
                        os.replace(temp_file, drive_links_file)
                        
                        # Verify structure
                        individual_sources = [k for k in drive_file_ids.keys() if not k.startswith('__')]
                        sample_source = individual_sources[0] if individual_sources else None
                        
                        if sample_source:
                            if country_code in saved_data and 'Intraday' in saved_data[country_code]:
                                if sample_source in saved_data[country_code]['Intraday']:
                                    source_data = saved_data[country_code]['Intraday'][sample_source]
                                    if 'percentage' in source_data and 'absolute' in source_data:
                                        file_size = os.path.getsize(drive_links_file)
                                        print(f"  ✓ Drive links saved to {drive_links_file}")
                                        print(f"     Full path: {drive_links_file_path}")
                                        print(f"     File size: {file_size} bytes")
                                        print(f"     ✓ Verified structure (Intraday + Yesterday)")
                                    else:
                                        print(f"  ⚠ WARNING: OLD structure detected! Missing percentage/absolute")
                                else:
                                    print(f"  ⚠ WARNING: Source {sample_source} not in saved JSON")
                        
                        # Verify yesterday sections if they were saved
                        if '__yesterday__' in drive_file_ids:
                            if country_code in saved_data and 'Yesterday' in saved_data[country_code]:
                                if 'all_sources' in saved_data[country_code]['Yesterday']:
                                    print(f"     ✓ Verified Yesterday all_sources section")
                                else:
                                    print(f"  ⚠ WARNING: Yesterday section missing all_sources")
                        
                        if '__yesterday_aggregates__' in drive_file_ids:
                            if country_code in saved_data and 'Yesterday' in saved_data[country_code]:
                                if 'aggregates' in saved_data[country_code]['Yesterday']:
                                    print(f"     ✓ Verified Yesterday aggregates section")
                                else:
                                    print(f"  ⚠ WARNING: Yesterday section missing aggregates")
                        
                        # Verify preserved sections were restored
                        if preserved_sections:
                            for section_name in preserved_sections.keys():
                                if country_code in saved_data and section_name in saved_data[country_code]:
                                    print(f"     ✓ Verified preserved {section_name} section")
                                else:
                                    print(f"  ⚠ WARNING: Failed to restore {section_name} section")
                        
                    except ValueError as e:
                        print(f"  ✗ JSON validation error: {e}")
                        if os.path.exists(temp_file):
                            os.remove(temp_file)
                        raise
                    except PermissionError as e:
                        print(f"  ✗ Permission error: {e}")
                        if os.path.exists(temp_file):
                            os.remove(temp_file)
                        raise
                    except Exception as e:
                        print(f"  ✗ Error writing file: {e}")
                        if os.path.exists(temp_file):
                            os.remove(temp_file)
                        raise
                else:
                    print("\n⚠ Warning: No Drive file IDs collected - JSON not updated")
                    print("   Check if uploads succeeded above")
            
            # Phase 4: Update Summary Table in Google Sheets
            update_summary_table_worksheet(corrected_data, country_code=country_code)
            
            print(f"\n✓ {country_code} COMPLETE!")
        
        print_sheets_summary()
        print_drive_summary()
        
        # Create timestamp file
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')
        with open('plots/last_update.html', 'w') as f:
            f.write(f'<p>Last updated: {timestamp}</p>')
        
        print(f"\n" + "=" * 80)
        print(f"✓ ALL COUNTRIES COMPLETE!")
        print("=" * 80)
        if args.source:
            total_count = sum(total_plots_generated.values())
            print(f"   - {DISPLAY_NAMES[args.source]} plots: {total_count}/{len(countries_to_process)} countries with data")
            for country, count in total_plots_generated.items():
                status = "✓ Generated" if count > 0 else "⚠ No data"
                print(f"     • {country}: {status}")
        else:
            total_count = sum(total_plots_generated.values())
            print(f"   - {total_count} source plots generated across {len(countries_to_process)} countries")
            for country, count in total_plots_generated.items():
                print(f"     • {country}: {count}/12 sources + yesterday (all + aggregates)")
            print(f"   - Summary tables updated in Google Sheets")
        print("=" * 80)
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

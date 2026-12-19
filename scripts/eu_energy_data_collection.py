from entsoe import EntsoePandasClient
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import numpy as np
import calendar
import os
import json
import sys
import argparse
import time

# Define energy source categories to analyze
# Keywords match exact ENTSO-E column names (verified against transparency platform)
from config import (EU_COUNTRIES as eu_countries, NON_EU_COUNTRIES as non_eu_countries,
                    ENTSOE_COUNTRIES, SOURCE_KEYWORDS, ENERGY_SOURCES as energy_sources)
from ned_client import fetch_ned_generation_monthly
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from entsoe.exceptions import NoMatchingDataError, PaginationError

# ============================================================================
# ENTSO-E FETCHING: one request per month, several countries at once, visible retries
# ============================================================================
# ENTSOE_WORKERS: how many (country, year) jobs download at the same time. ENTSO-E allows 400 requests per minute
# per API key; the same key is used by the intraday workflow. Change it here or with the ENTSOE_WORKERS variable.
ENTSOE_WORKERS = int(os.environ.get('ENTSOE_WORKERS', '5'))
ENTSOE_TIMEOUT_SECONDS = 120                      # a request that hangs longer than this counts as failed
ENTSOE_RETRY_WAITS = (5, 15, 30, 60, 120)         # waits between attempts: 6 attempts per request in total
ENTSOE_MONTH_ATTEMPTS_BEFORE_SPLIT = 2            # a whole-month request that fails twice is cut into 10-day pieces


class CollectionError(Exception):
    """Data for a country and year could not be collected completely. It must never be saved as zeros."""


class _ThreadLogStdout:
    """Per-thread log buffer, so the lines of a parallel job stay together instead of interleaving."""
    def __init__(self, real):
        self.real = real
        self.local = threading.local()

    def write(self, text):
        buf = getattr(self.local, 'buf', None)
        if buf is None:
            return self.real.write(text)
        buf.append(text)
        return len(text)

    def flush(self):
        self.real.flush()

    def __getattr__(self, name):
        return getattr(self.real, name)


_thread_clients = threading.local()


def get_thread_client(api_key):
    """One ENTSO-E client per thread (a requests session is not meant to be shared between threads).
    The library's own retry (it sleeps 60 s per attempt on HTTP 599 and 527) is switched off: retries are
    done here, with a visible message for each failed attempt."""
    client = getattr(_thread_clients, 'client', None)
    if client is None:
        client = EntsoePandasClient(api_key=api_key, retry_count=1, timeout=ENTSOE_TIMEOUT_SECONDS)
        _thread_clients.client = client
    return client

def get_or_create_country_sheet(gc, drive_service, country_code='EU'):
    """
    Get or create country-specific electricity data sheet
    Structure: EU-Electricity-Plots/[Country]/[Country] Electricity Production Data
    
    Args:
        gc: gspread client
        drive_service: Google Drive API service (or None)
        country_code: Country code (EU, DE, FR, etc.)
    
    Returns: gspread Spreadsheet object
    """
    import json
    import os
    
    sheet_name = f'{country_code} Electricity Production Data'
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
                    # through to the Drive search / create-new logic below
                    # instead of silently reopening and writing to a
                    # deleted sheet indefinitely.
                    if drive_service:
                        file_meta = drive_service.files().get(fileId=sheet_id, fields='trashed').execute()
                        if file_meta.get('trashed'):
                            print(f"  ⚠ Sheet ID in JSON points to a trashed sheet, will search Drive before creating new")
                            spreadsheet = None
                        else:
                            print(f"✓ Opened existing sheet: {sheet_name}")
                    else:
                        print(f"✓ Opened existing sheet: {sheet_name}")
                except:
                    print(f"  ⚠ Sheet ID in JSON is invalid, will search Drive before creating new")
        except:
            pass

    # JSON didn't have it (or the ID was stale) -- before creating a new sheet,
    # search Drive by name first. This mirrors get_or_create_drive_folder's
    # existing search-before-create pattern above, which the spreadsheet
    # lookup was missing entirely. Without this, any run that loses track of
    # drive_links.json (corrupted file, race with a concurrent workflow, etc.)
    # would silently create a same-named orphan spreadsheet instead of finding
    # the real one -- which is exactly what happened before this fix existed.
    if spreadsheet is None and drive_service:
        try:
            query = (f"name='{sheet_name}' and "
                     f"mimeType='application/vnd.google-apps.spreadsheet' and trashed=false")
            results = drive_service.files().list(q=query, spaces='drive', fields='files(id, name, createdTime)').execute()
            found = results.get('files', [])

            if found:
                # If Drive search itself finds more than one, that's a
                # pre-existing duplicate this fix can't resolve on its own --
                # don't guess, just report it and pick the oldest as the
                # least-surprising choice while flagging it loudly.
                if len(found) > 1:
                    print(f"  ⚠ Found {len(found)} existing sheets named '{sheet_name}' in Drive -- "
                          f"this is a pre-existing duplicate, not something this run created. "
                          f"Using the oldest by creation time; run the duplicate-detection script "
                          f"to review and merge the others.")
                    found.sort(key=lambda f: f.get('createdTime', ''))

                sheet_id = found[0]['id']
                spreadsheet = gc.open_by_key(sheet_id)
                print(f"✓ Found existing sheet via Drive search: {sheet_name}")
        except Exception as e:
            print(f"  ⚠ Drive search for existing sheet failed: {e}")
    
    # Sheet doesn't exist or JSON doesn't have it - create new
    if spreadsheet is None:
        print(f"  Creating new sheet: {sheet_name}")
        spreadsheet = gc.create(sheet_name)
        is_new_sheet = True
    
    # Move to correct Drive folder and set permissions (for both new and existing sheets)
    if drive_service:
        try:
            # Only move if it's a new sheet
            if is_new_sheet:
                # Get or create: EU-Electricity-Plots/[Country]/
                root_folder_id = get_or_create_drive_folder(drive_service, 'EU-Electricity-Plots')
                country_folder_id = get_or_create_drive_folder(drive_service, country_code, root_folder_id)
                
                # Move spreadsheet to country folder
                file = drive_service.files().get(fileId=spreadsheet.id, fields='parents').execute()
                previous_parents = ",".join(file.get('parents', []))
                
                drive_service.files().update(
                    fileId=spreadsheet.id,
                    addParents=country_folder_id,
                    removeParents=previous_parents,
                    fields='id, parents'
                ).execute()
                
                print(f"  ✓ Moved sheet to: EU-Electricity-Plots/{country_code}/")
            
            # Set permissions: Anyone with link can view (ALWAYS, even for existing sheets)
            try:
                permission = {
                    'type': 'anyone',
                    'role': 'reader'
                }
                drive_service.permissions().create(
                    fileId=spreadsheet.id,
                    body=permission,
                    fields='id'
                ).execute()
                print(f"  ✓ Set permissions: Anyone with link can view")
            except Exception as e:
                # Permission might already exist, that's okay
                if 'already exists' not in str(e).lower():
                    print(f"  ⚠ Could not set permissions: {e}")
                
        except Exception as e:
            print(f"  ⚠ Could not organize in Drive: {e}")
    
    # Save sheet ID to JSON
    try:
        # Load existing links
        links = {}
        if os.path.exists(drive_links_file):
            with open(drive_links_file, 'r') as f:
                links = json.load(f)
        
        # Update with sheet ID
        if country_code not in links:
            links[country_code] = {}
        links[country_code]['data_sheet_id'] = spreadsheet.id
        
        # Save back
        os.makedirs('plots', exist_ok=True)
        with open(drive_links_file, 'w') as f:
            json.dump(links, f, indent=2)
        
        print(f"  ✓ Saved sheet ID to drive_links.json")
    except Exception as e:
        print(f"  ⚠ Could not save to JSON: {e}")
    
    return spreadsheet


def get_or_create_drive_folder(service, folder_name, parent_id=None, share_with_email=None):
    """
    Get or create a folder in Google Drive
    Optionally shares with specified email
    Returns folder ID
    """
    # Search for existing folder
    query = f"name='{folder_name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    if parent_id:
        query += f" and '{parent_id}' in parents"
    
    results = service.files().list(
        q=query,
        spaces='drive',
        fields='files(id, name)'
    ).execute()
    
    folders = results.get('files', [])
    
    if folders:
        folder_id = folders[0]['id']
        folder_already_existed = True
    else:
        # Create folder if it doesn't exist
        file_metadata = {
            'name': folder_name,
            'mimeType': 'application/vnd.google-apps.folder'
        }
        if parent_id:
            file_metadata['parents'] = [parent_id]
        
        folder = service.files().create(body=file_metadata, fields='id').execute()
        folder_id = folder.get('id')
        print(f"  Created Drive folder: {folder_name}")
        folder_already_existed = False
    
    # Share with email if provided (do this regardless of whether folder existed)
    if share_with_email:
        try:
            # Check if already shared with this email
            permissions = service.permissions().list(fileId=folder_id, fields='permissions(emailAddress)').execute()
            existing_emails = [p.get('emailAddress') for p in permissions.get('permissions', [])]
            
            if share_with_email not in existing_emails:
                permission = {
                    'type': 'user',
                    'role': 'writer',  # Or 'reader' if you only want view access
                    'emailAddress': share_with_email
                }
                service.permissions().create(
                    fileId=folder_id,
                    body=permission,
                    sendNotificationEmail=False  # Don't spam with emails
                ).execute()
                print(f"  ✓ Shared folder '{folder_name}' with {share_with_email}")
            else:
                if folder_already_existed:
                    print(f"  ✓ Folder '{folder_name}' already shared with {share_with_email}")
        except Exception as e:
            print(f"  ⚠ Could not share folder '{folder_name}': {e}")
    
    return folder_id


def generate_10day_chunks(year, current_year, current_date):
    """
    Generate 10-day chunks for a year to avoid ENTSO-E's 1000-row API limit
    Returns list of (start, end, month) tuples
    
    Strategy:
    - 31-day months: 10 + 10 + 10 + 1 day chunks (4 chunks)
    - 30-day months: 10 + 10 + 10 day chunks (3 chunks)
    - 28/29-day months: 10 + 10 + 8/9 day chunks (3 chunks)
    
    For current year, only generates chunks up to current date
    """
    from datetime import datetime, timedelta
    import calendar
    
    chunks = []
    
    for month in range(1, 13):
        # Skip future months in current year
        if year == current_year and month > current_date.month:
            break
            
        days_in_month = calendar.monthrange(year, month)[1]
        
        # For current month in current year, only go up to current day
        if year == current_year and month == current_date.month:
            days_in_month = current_date.day
        
        # Generate chunks for this month
        day = 1
        while day <= days_in_month:
            chunk_start = datetime(year, month, day)
            
            # Determine chunk end
            if days_in_month - day + 1 >= 10:
                # Normal 10-day chunk
                chunk_end = datetime(year, month, min(day + 9, days_in_month))
                day += 10
            else:
                # Remaining days (1-9 days)
                chunk_end = datetime(year, month, days_in_month)
                day = days_in_month + 1
            
            chunks.append((chunk_start, chunk_end, month))
    
    return chunks


def generate_month_chunks(year, current_year, current_date):
    """One (start, end, month) tuple per calendar month; for the current year up to the current day."""
    chunks = []
    for month in range(1, 13):
        if year == current_year and month > current_date.month:
            break
        last_day = calendar.monthrange(year, month)[1]
        if year == current_year and month == current_date.month:
            last_day = current_date.day
        chunks.append((datetime(year, month, 1), datetime(year, month, last_day), month))
    return chunks


def _query_with_retries(client, country, label, start, end, attempts):
    """One ENTSO-E request. Returns a DataFrame, or None if ENTSO-E has no data for the period.
    Raises the last error after `attempts` failed attempts; every failed attempt is printed."""
    start_ts = pd.Timestamp(start, tz='Europe/Brussels')
    # IMPORTANT: ENTSO-E API treats end as EXCLUSIVE
    end_ts = pd.Timestamp(end + timedelta(days=1), tz='Europe/Brussels')
    for attempt in range(1, attempts + 1):
        try:
            return client.query_generation(country, start=start_ts, end=end_ts)
        except NoMatchingDataError:
            return None                      # no data published for this period: not a failure
        except PaginationError:
            raise                            # the period is too large: the caller splits it
        except Exception as e:
            if attempt >= attempts:
                print(f"    ✗ {country} {label}: attempt {attempt}/{attempts} failed ({type(e).__name__}: {e}) - giving up")
                raise
            wait = ENTSOE_RETRY_WAITS[min(attempt - 1, len(ENTSOE_RETRY_WAITS) - 1)]
            print(f"    ⚠ {country} {label}: attempt {attempt}/{attempts} failed ({type(e).__name__}: {e}) - retrying in {wait}s")
            time.sleep(wait)


def _fetch_month(client, country, chunk_start, chunk_end):
    """One calendar month in ONE request. If ENTSO-E refuses it as too large, or it keeps failing, the month is
    fetched as 10-day pieces instead (the old way), each piece with its full number of retries."""
    label = chunk_start.strftime('%Y-%m')
    month_attempts = ENTSOE_MONTH_ATTEMPTS_BEFORE_SPLIT
    total_attempts = len(ENTSOE_RETRY_WAITS) + 1
    try:
        return [(label, _query_with_retries(client, country, label, chunk_start, chunk_end, month_attempts))]
    except Exception as e:
        reason = type(e).__name__
    print(f"    ↪ {country} {label}: whole-month request did not work ({reason}), fetching it in 10-day pieces")
    pieces = []
    day = chunk_start
    while day <= chunk_end:
        piece_end = min(day + timedelta(days=9), chunk_end)
        piece_label = f"{day.date()} to {piece_end.date()}"
        pieces.append((piece_label, _query_with_retries(client, country, piece_label, day, piece_end, total_attempts)))
        day = piece_end + timedelta(days=1)
    return pieces


def fetch_entsoe_full_year(client, country, year, current_year, current_date):
    """
    Fetch a whole year (for the current year up to today) for one country: one request per calendar month.
    Any month that cannot be fetched after all retries raises CollectionError - the year is then NOT saved,
    so a gap can never end up in the sheet. A month ENTSO-E has no data for is simply left out.
    Also used for NL's pre-2021 years, which use ENTSO-E for every source except Solar/Wind.
    """
    chunks = generate_month_chunks(year, current_year, current_date)
    print(f"    Fetching {len(chunks)} months (one request each)...")
    frames = []
    for chunk_start, chunk_end, month in chunks:
        try:
            parts = _fetch_month(client, country, chunk_start, chunk_end)
        except Exception as e:
            raise CollectionError(f"{country} {year}-{month:02d} could not be fetched: {type(e).__name__}: {e}") from e
        month_rows = 0
        for _label, frame in parts:
            if frame is not None and not frame.empty:
                frames.append(frame)
                month_rows += frame.shape[0]
        if month_rows:
            print(f"    ✓ {year}-{month:02d}: {month_rows} rows")
        else:
            print(f"    ⚠ {year}-{month:02d}: no data")

    if not frames:
        print(f"    ⚠ No data returned for {country} {year}")
        return None

    generation_data = pd.concat(frames, axis=0).sort_index()
    print(f"    ✓ Combined {len(chunks)} months: {generation_data.shape[0]} total rows with {generation_data.shape[1]} generation types")
    return generation_data


def resample_to_monthly_avg_mw(generation_data, year, max_month):
    """
    Convert native-resolution generation data (ENTSO-E's typical shape) into
    a ~12-row monthly DataFrame of average MW per column -- the same unit
    convention as ned.nl's monthly-granularity 'capacity' figures. This is
    what lets ENTSO-E data and ned.nl data be combined column-wise into one
    unified monthly DataFrame (see NL's pre-2021 hybrid branch below), so
    the existing per-source processing loop can run once, unmodified, over
    the combined result -- rather than needing separate merge logic for
    'All Renewables' / 'Total Generation'.

    Uses the same time_diffs-weighting the main processing loop already
    uses, just inverted (energy / hours = average power, instead of
    power * hours = energy).
    """
    if len(generation_data) > 1:
        time_diffs = generation_data.index.to_series().diff().dt.total_seconds() / 3600
        time_diffs = time_diffs.fillna(time_diffs.median())
    else:
        time_diffs = pd.Series([1.0] * len(generation_data), index=generation_data.index)

    monthly_rows = {}
    for month in range(1, max_month + 1):
        month_mask = generation_data.index.month == month
        if not month_mask.any():
            continue

        days_in_month = calendar.monthrange(year, month)[1]
        hours_in_month = days_in_month * 24

        month_avg_mw = {}
        for col in generation_data.columns:
            if isinstance(col, tuple) and 'Actual Consumption' in col:
                continue
            energy_mwh = (generation_data[col] * time_diffs)[month_mask].sum()
            month_avg_mw[col] = energy_mwh / hours_in_month

        ts = pd.Timestamp(year=year, month=month, day=1, tz=generation_data.index.tz)
        monthly_rows[ts] = month_avg_mw

    if not monthly_rows:
        return pd.DataFrame()

    return pd.DataFrame(monthly_rows).T.sort_index()


def get_all_energy_data_for_country_year(client, country, year):
    """
    Get all energy generation data for a specific country and year with single API call
    Returns structured data for all energy types
    Robust retry logic with exponential backoff
    """
    import time

    # Get current date for comparison
    current_date = datetime.now()
    current_year = current_date.year
    
    # Determine max_month for later use
    if year == current_year:
        max_month = current_date.month
    else:
        max_month = 12

    print(f"  Querying {country} for {year}...")

    if country == 'NL' and year >= 2021:
        # Uses ned.nl's monthly granularity directly (not 15-minute), since
        # this script only needs monthly totals. This also sidesteps ned.nl's
        # Hydra pagination entirely for this use case -- a 15-minute fetch
        # for a full year would need 1000+ paginated requests; monthly
        # granularity needs about 12 rows per type, no pagination at all.
        year_start = datetime(year, 1, 1)
        if year == current_year:
            year_last_inclusive = current_date
        else:
            year_last_inclusive = datetime(year, 12, 31)
        year_end_exclusive = year_last_inclusive + timedelta(days=1)

        start_str = year_start.strftime('%Y-%m-%d')
        end_str = year_end_exclusive.strftime('%Y-%m-%d')

        print(f"    Fetching NL {year} via ned.nl monthly granularity ({start_str} to {end_str})...")

        try:
            generation_data = fetch_ned_generation_monthly(start_str, end_str)
        except Exception as e:
            print(f"    ✗ ned.nl fetch failed for NL {year}: {e}")
            raise CollectionError(f"NL {year}: ned.nl fetch failed: {type(e).__name__}: {e}") from e

        if generation_data.empty:
            print(f"    ⚠ No data returned for NL {year} from ned.nl")
            return None

        print(f"    ✓ ned.nl: {generation_data.shape[0]} total rows with {generation_data.shape[1]} generation types")

    elif country == 'NL' and year <= 2020:
        # HYBRID YEARS: ned.nl's own documentation confirms not every type
        # has data back to 2016 ("bij sommige energiedragers wel zo vroeg
        # als januari 2016" -- "for SOME energy carriers as early as
        # January 2016"), and NL's own sheet showed no Gas data before 2020.
        # Rather than leave pre-2021 gaps, this uses ENTSO-E as the base for
        # every source (Gas, Coal, Nuclear, Biomass, Waste, Hydro, Oil,
        # Other -- ENTSO-E's own numbers for NL were never flagged as wrong
        # for these), then overlays ned.nl's Solar / Wind Onshore / Wind
        # Offshore on top, since ENTSO-E's known problem with NL specifically
        # is underreporting those.
        print(f"    NL {year} <= 2020: hybrid mode (ENTSO-E base + ned.nl solar/wind overlay)")

        generation_data_entsoe = fetch_entsoe_full_year(client, country, year, current_year, current_date)
        if generation_data_entsoe is None:
            return None

        entsoe_monthly = resample_to_monthly_avg_mw(generation_data_entsoe, year, max_month)
        if entsoe_monthly.empty:
            print(f"    ⚠ Resampling ENTSO-E data to monthly failed for NL {year}")
            return None

        year_start_str = f'{year}-01-01'
        year_end_str = f'{year + 1}-01-01'
        print(f"    Fetching ned.nl solar/wind overlay for {year} ({year_start_str} to {year_end_str})...")

        try:
            ned_monthly = fetch_ned_generation_monthly(year_start_str, year_end_str)
        except Exception as e:
            print(f"    ✗ ned.nl overlay fetch failed for NL {year}: {e} -- "
                  f"falling back to ENTSO-E's own solar/wind for this year")
            ned_monthly = pd.DataFrame()

        overlay_keywords = ['Solar', 'Wind Onshore', 'Wind Offshore']
        combined = entsoe_monthly.copy()

        if not ned_monthly.empty:
            # Drop ENTSO-E's own columns for these keywords so only ned.nl's
            # versions remain -- avoids double-counting if both existed.
            cols_to_drop = [col for col in combined.columns if any(kw in col for kw in overlay_keywords)]
            combined = combined.drop(columns=cols_to_drop)

            for col in overlay_keywords:
                if col in ned_monthly.columns:
                    combined[col] = ned_monthly[col].reindex(combined.index, method='nearest')
                    print(f"    ✓ Overlaid ned.nl '{col}' onto ENTSO-E base for NL {year}")
                else:
                    print(f"    ⚠ ned.nl had no '{col}' data for NL {year} -- ENTSO-E's own value was dropped "
                          f"and NOT replaced, this source will read as 0 for {year}. Needs manual review.")

        generation_data = combined
        print(f"    ✓ NL {year} hybrid: {generation_data.shape[0]} monthly rows, {generation_data.shape[1]} columns")

    elif country == 'NL':
        # Unreachable given the >= 2021 / <= 2020 branches above cover every
        # integer year, but kept as an explicit guard rather than silently
        # falling through to the ENTSO-E-only path below for NL.
        print(f"    ✗ Unexpected year value for NL: {year}")
        return None

    else:
        generation_data = fetch_entsoe_full_year(client, country, year, current_year, current_date)
        if generation_data is None:
            return None

    # Now process the combined data (single try block for processing)
    try:
        # Calculate time differences for variable resolution handling
        if len(generation_data) > 1:
            time_diffs = generation_data.index.to_series().diff().dt.total_seconds() / 3600
            time_diffs = time_diffs.fillna(time_diffs.median())
            
            # NL-specific fix only: ned.nl returns one row per MONTH (not
            # native resolution like every other country's 15-min/hourly
            # ENTSO-E data), so the current, still-in-progress month's row
            # otherwise gets weighted by the PREVIOUS month's full length
            # (e.g. August 1st's row gets diffed against July 1st -- 31
            # days), multiplying a single real day's average rate by a
            # full month's worth of hours. Every other country's last row
            # is already a short, correct native-resolution interval and
            # must not be touched here.
            if country == 'NL' and year == current_year:
                month_start = datetime(year, max_month, 1)
                hours_elapsed_this_month = (current_date - month_start).total_seconds() / 3600 + 24
                time_diffs.iloc[-1] = hours_elapsed_this_month
            
            # Debug info for Spain in 2022 (to track the resolution issue we fixed)
            if country == 'ES' and year == 2022:
                unique_intervals = time_diffs.unique()
                print(f"      Spain 2022 time intervals: {sorted(unique_intervals)} hours")
        else:
            time_diffs = pd.Series([1.0] * len(generation_data), index=generation_data.index)

        # Initialize result structure for this country-year
        country_year_data = {}

        # Process each energy source type
        for source_name, source_keywords in energy_sources.items():
            # Find relevant columns
            if source_keywords == 'ALL':
                relevant_columns = [
                    col for col in generation_data.columns
                    if not (isinstance(col, tuple) and 'Actual Consumption' in col)
                ]
                energy_series = generation_data[relevant_columns].sum(axis=1)
            else:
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
                        energy_series = generation_data[relevant_columns].sum(axis=1)
                else:
                    energy_series = pd.Series(0, index=generation_data.index)

            # Convert power to energy using actual time intervals
            energy_data = energy_series * time_diffs

            # Calculate monthly totals
            monthly_data = {month: 0 for month in range(1, 13)}
            total_gwh = 0

            for month in range(1, max_month + 1):
                month_mask = energy_data.index.month == month
                if month_mask.any():
                    monthly_sum = energy_data[month_mask].sum() / 1000  # Convert to GWh
                    monthly_data[month] = monthly_sum
                    total_gwh += monthly_sum

            # Store results for this energy source
            country_year_data[source_name] = {
                'monthly': monthly_data,
                'total': total_gwh,
                'columns_used': relevant_columns
            }

            if total_gwh > 1:  # Only print if significant production
                print(f"      {source_name}: {total_gwh:.1f} GWh ({len(relevant_columns)} columns)")

        # Add debugging for missing columns (for specific countries/years)
        debug_countries = {
            'CZ': 2024,  # Czech Republic 2024+
            'DE': 2015  # Germany 2015+
        }

        if country in debug_countries and year >= debug_countries[country]:
            print(f"      === DEBUG: All available columns for {country} {year} ===")
            for i, col in enumerate(generation_data.columns):
                print(f"        {i + 1:2d}. {col}")

            # Find unmatched columns
            all_matched_columns = set()
            for source_name, source_keywords in energy_sources.items():
                if source_keywords != 'ALL':
                    for keyword in source_keywords:
                        matching_cols = [col for col in generation_data.columns if keyword in col]
                        all_matched_columns.update(matching_cols)

            unmatched_columns = set(generation_data.columns) - all_matched_columns
            if unmatched_columns:
                print(f"      === UNMATCHED COLUMNS (potential missing sources) ===")
                unmatched_with_totals = []

                for col in unmatched_columns:
                    # Calculate total energy for this unmatched column
                    col_data = generation_data[col] * time_diffs
                    col_total = 0
                    for month in range(1, max_month + 1):
                        month_mask = col_data.index.month == month
                        if month_mask.any():
                            col_total += col_data[month_mask].sum() / 1000
                    if col_total > 10:  # Only show significant unmatched sources
                        unmatched_with_totals.append((col, col_total))

                # Sort by energy total (largest first)
                unmatched_with_totals.sort(key=lambda x: x[1], reverse=True)

                renewable_keywords = ['Solar', 'Wind', 'Hydro', 'Biomass', 'Geothermal', 'renewable']

                print(f"      --- MISSING RENEWABLES ---")
                renewable_total = 0
                for col, total in unmatched_with_totals:
                    col_str = str(col).lower()
                    if any(keyword.lower() in col_str for keyword in renewable_keywords):
                        print(f"        {col}: {total:.1f} GWh")
                        renewable_total += total
                print(f"      Total missing renewables: {renewable_total:.1f} GWh")

                print(f"      --- MISSING NON-RENEWABLES ---")
                non_renewable_total = 0
                for col, total in unmatched_with_totals:
                    col_str = str(col).lower()
                    if not any(keyword.lower() in col_str for keyword in renewable_keywords):
                        print(f"        {col}: {total:.1f} GWh")
                        non_renewable_total += total
                print(f"      Total missing non-renewables: {non_renewable_total:.1f} GWh")

            print(f"      === END DEBUG ===")

        # Success! Return the processed data
        return country_year_data

    except Exception as e:
        print(f"    ✗ Error processing data for {country} {year}: {e}")
        import traceback
        traceback.print_exc()
        raise CollectionError(f"{country} {year}: processing failed: {type(e).__name__}: {e}") from e


def process_all_countries_and_years(client, years_to_analyze, countries_to_query, eu_countries_list):
    """Returns (all_results, failed). `failed` maps (country, year) to the error message of every country and
    year that could not be collected completely; those are NOT in all_results and must not be saved."""
    print(f"\nProcessing {len(countries_to_query)} countries for {len(years_to_analyze)} years...")
    print(f"Country-year jobs: {len(countries_to_query) * len(years_to_analyze)}, "
          f"{ENTSOE_WORKERS} at the same time (ENTSOE_WORKERS)")

    # Initialize result structure
    all_results = {}
    for source_name in energy_sources.keys():
        all_results[source_name] = {
            'year_data': {year: {month: 0 for month in range(1, 13)} for year in years_to_analyze},
            'country_data': {year: {} for year in years_to_analyze},
            'country_monthly_data': {}  # NEW: Store monthly data per country
        }

    # ---- Phase 1: download and process every (country, year) in parallel ----
    jobs = [(country, year) for country in countries_to_query for year in years_to_analyze]
    api_key = client.api_key
    results = {}
    failed = {}

    stdout_proxy = _ThreadLogStdout(sys.stdout)
    sys.stdout = stdout_proxy

    def run_job(country, year):
        stdout_proxy.local.buf = []
        try:
            print(f"  {country} {year}:")
            data = get_all_energy_data_for_country_year(get_thread_client(api_key), country, year)
            return country, year, data, None, ''.join(stdout_proxy.local.buf)
        except Exception as e:
            print(f"  ✗ {country} {year} FAILED: {type(e).__name__}: {e}")
            return country, year, None, f"{type(e).__name__}: {e}", ''.join(stdout_proxy.local.buf)
        finally:
            stdout_proxy.local.buf = None

    try:
        done = 0
        with ThreadPoolExecutor(max_workers=ENTSOE_WORKERS) as pool:
            futures = [pool.submit(run_job, c, y) for c, y in jobs]
            for fut in as_completed(futures):
                country, year, data, error, log = fut.result()
                done += 1
                sys.stdout = stdout_proxy.real       # print the finished job's log in one piece
                print(log, end='')
                print(f"  Progress: {done}/{len(jobs)} ({done / len(jobs) * 100:.1f}%)")
                sys.stdout = stdout_proxy
                if error:
                    failed[(country, year)] = error
                else:
                    results[(country, year)] = data
    finally:
        sys.stdout = stdout_proxy.real

    # ---- Phase 2: put the results together in the original order (same sums as before, in the same order) ----
    for country in countries_to_query:
        for year in years_to_analyze:
            if (country, year) in failed:
                continue                      # never saved, not even as zeros
            country_year_data = results[(country, year)]

            if country_year_data:
                # Distribute the data to appropriate structures
                for source_name in energy_sources.keys():
                    source_data = country_year_data[source_name]

                    # Add to country yearly totals
                    all_results[source_name]['country_data'][year][country] = source_data['total']

                    # NEW: Store monthly data per country
                    if country not in all_results[source_name]['country_monthly_data']:
                        all_results[source_name]['country_monthly_data'][country] = {}
                    if year not in all_results[source_name]['country_monthly_data'][country]:
                        all_results[source_name]['country_monthly_data'][country][year] = {}
                    
                    for month in range(1, 13):
                        all_results[source_name]['country_monthly_data'][country][year][month] = source_data['monthly'][month]

                    # Add to EU totals only for EU member states
                    if country in eu_countries_list:
                        for month in range(1, 13):
                            all_results[source_name]['year_data'][year][month] += source_data['monthly'][month]
            else:
                # Handle missing data
                for source_name in energy_sources.keys():
                    all_results[source_name]['country_data'][year][country] = 0
                    if country not in all_results[source_name]['country_monthly_data']:
                        all_results[source_name]['country_monthly_data'][country] = {}
                    if year not in all_results[source_name]['country_monthly_data'][country]:
                        all_results[source_name]['country_monthly_data'][country][year] = {}
                    for month in range(1, 13):
                        all_results[source_name]['country_monthly_data'][country][year][month] = 0
                    # Only add zeros to EU aggregate if EU member
                    if country in eu_countries_list:
                        pass  # zeros already initialized in all_results

    return all_results, failed


# ============================================================================
# GOOGLE SHEETS ACCESS: few, paced and retried requests
# ============================================================================
# Per country this script used to read EVERY worksheet one by one, then clear and rewrite each source worksheet,
# with a fixed 3 s sleep after every call: about 150 s of sleeping per country, about 90 minutes per night.
# Now all source worksheets are read in ONE request and written in ONE request, and every request goes through
# PacedHTTPClient, which
#   - keeps at least SHEETS_MIN_GAP_SECONDS between two requests (this script alone stays far under Google's
#     default limit of 60 reads and 60 writes a minute per user; all workflows share one service account),
#   - retries rate-limit (429) and server errors with growing waits, instead of treating a failed read as
#     an empty worksheet,
#   - counts the requests, so the run log shows what was used (print_sheets_summary).
SHEETS_MIN_GAP_SECONDS = 1.2
SHEETS_RATE_LIMIT_WAITS = (20, 60, 120)     # HTTP 429: Google's quota is per minute, so wait longer
SHEETS_SERVER_ERROR_WAITS = (10, 20, 40)    # HTTP 500, 502, 503, 504 and dropped connections
SHEETS_STATS = {'reads': 0, 'writes': 0, 'retries': 0, 'waited_seconds': 0.0}
_last_sheets_request = [0.0]

try:
    import gspread
    from gspread.http_client import HTTPClient as _GspreadHTTPClient
    import requests as _requests

    class PacedHTTPClient(_GspreadHTTPClient):
        def request(self, method, endpoint, *args, **kwargs):
            attempt = 0
            while True:
                gap = SHEETS_MIN_GAP_SECONDS - (time.monotonic() - _last_sheets_request[0])
                if gap > 0:
                    time.sleep(gap)
                    SHEETS_STATS['waited_seconds'] += gap
                _last_sheets_request[0] = time.monotonic()
                SHEETS_STATS['reads' if str(method).lower() == 'get' else 'writes'] += 1
                try:
                    return super().request(method, endpoint, *args, **kwargs)
                except gspread.exceptions.APIError as e:
                    error = e
                    status = getattr(e.response, 'status_code', None)
                    reason = f"HTTP {status}"
                    waits = (SHEETS_RATE_LIMIT_WAITS if status == 429
                             else SHEETS_SERVER_ERROR_WAITS if status in (500, 502, 503, 504) else None)
                except (_requests.exceptions.ConnectionError, _requests.exceptions.Timeout) as e:
                    error = e
                    reason = type(e).__name__
                    waits = SHEETS_SERVER_ERROR_WAITS
                if waits is None or attempt >= len(waits):
                    raise error
                wait = waits[attempt]
                attempt += 1
                print(f"  ⚠ Google Sheets request failed ({reason}), retrying in {wait}s...")
                SHEETS_STATS['retries'] += 1
                SHEETS_STATS['waited_seconds'] += wait
                time.sleep(wait)
except ImportError:
    PacedHTTPClient = None   # gspread is not installed: save_all_data_to_google_sheets_with_merge fails clearly


def print_sheets_summary():
    st = SHEETS_STATS
    print(f"📊 Google Sheets requests this run: {st['reads']} reads, {st['writes']} writes "
          f"({st['retries']} retries, {st['waited_seconds']:.0f}s spent pacing or waiting)")


def quote_title(title):
    """A worksheet title as it appears in a range such as 'Solar Monthly Production'!A1."""
    return "'" + title.replace("'", "''") + "'"


def read_worksheets_batch(gc, spreadsheet, titles):
    """The values of many worksheets in ONE request: {title: rows}. Rows are padded to equal width, exactly
    like get_all_values. A failed read RAISES: it must never be mistaken for an empty worksheet, because the
    merge would then rewrite the worksheet from the new data alone and lose the other years."""
    from gspread.utils import fill_gaps
    if not titles:
        return {}
    result = gc.http_client.values_batch_get(spreadsheet.id, [quote_title(t) for t in titles])
    value_ranges = result.get('valueRanges', [])
    if len(value_ranges) != len(titles):
        raise RuntimeError(f"Asked for {len(titles)} worksheets, got {len(value_ranges)} back")
    return {title: fill_gaps(vr.get('values', [])) for title, vr in zip(titles, value_ranges)}


def rows_covering_existing(final_rows, existing_values):
    """The new rows, padded with empty cells so they also cover everything the worksheet held before.
    Writing these rows is the same as clearing the worksheet and then writing the new rows, but it is ONE
    atomic step, so a failure can never leave a worksheet empty (clear then update could)."""
    rows = max(len(final_rows), len(existing_values))
    cols = max(max((len(r) for r in final_rows), default=0), max((len(r) for r in existing_values), default=0))
    padded = [list(r) + [''] * (cols - len(r)) for r in final_rows]
    padded += [[''] * cols for _ in range(rows - len(final_rows))]
    return padded


def save_all_data_to_google_sheets_with_merge(all_data, month_names, country_code='EU', skip_years=None):
    """
    Save all energy source data to Google Sheets with merge capability
    Only updates the years being processed, preserves existing data
    Uses environment variables for credentials
    
    OPTIMIZED VERSION: Minimizes API calls with automatic rate limit recovery
    ALL FIXES APPLIED:
    - Issue 3: Increased read delays to 3s (from 2s)
    - Issue 4: Skip formatting to save write quota
    - Issue 5: Check worksheet exists before creating
    
    Args:
        all_data: Dictionary with all collected data
        month_names: List of month abbreviations
        country_code: Country code ('EU' for aggregate, 'DE' for Germany, etc.)
    """
    try:
        # Get Google credentials from environment variable
        google_creds_json = os.environ.get('GOOGLE_CREDENTIALS_JSON')
        if not google_creds_json:
            raise ValueError("GOOGLE_CREDENTIALS_JSON environment variable not set!")
        
        # Parse the JSON credentials
        creds_dict = json.loads(google_creds_json)
        
        import gspread
        from google.oauth2.service_account import Credentials
        
        scope = ['https://www.googleapis.com/auth/spreadsheets', 'https://www.googleapis.com/auth/drive']
        credentials = Credentials.from_service_account_info(creds_dict, scopes=scope)
        gc = gspread.authorize(credentials, http_client=PacedHTTPClient)

        # Initialize drive service for sheet organization
        from googleapiclient.discovery import build
        from google.oauth2.service_account import Credentials as ServiceAccountCredentials
        
        credentials_drive = ServiceAccountCredentials.from_service_account_info(
            creds_dict,
            scopes=['https://www.googleapis.com/auth/drive.file']
        )
        drive_service = build('drive', 'v3', credentials=credentials_drive)
        
        # Get or create country-specific sheet
        spreadsheet = get_or_create_country_sheet(gc, drive_service, country_code=country_code)
        
        print(f"\n{'='*80}")
        print(f"SAVING DATA FOR: {country_code}")
        print(f"{'='*80}")

        # ===== ONE request lists the worksheets, ONE request reads every source worksheet =====
        print("\n📖 Reading existing worksheets (one batched request)...")
        worksheet_cache = {ws.title: ws for ws in spreadsheet.worksheets()}
        source_titles = [f'{source_name} Monthly Production' for source_name in all_data]
        titles_to_read = [t for t in source_titles if t in worksheet_cache]
        existing_data_cache = read_worksheets_batch(gc, spreadsheet, titles_to_read)
        print(f"✓ Read {len(existing_data_cache)} worksheets\n")
        
        # ===== OPTIMIZATION: Prepare all updates, then batch write =====
        updates_to_apply = []  # List of (worksheet, data, title) tuples
        
        for source_name, source_data in all_data.items():
            # Extract the appropriate data based on country_code
            if country_code == 'EU':
                # Use EU aggregated data
                year_data = source_data['year_data']
            else:
                # Extract this specific country's monthly data
                if country_code not in source_data.get('country_monthly_data', {}):
                    print(f"  ⚠ No data for {country_code} in {source_name}, skipping...")
                    continue
                year_data = source_data['country_monthly_data'][country_code]

            worksheet_title = f'{source_name} Monthly Production'

            # ===== Existing worksheet from the cache, otherwise create it =====
            if worksheet_title in existing_data_cache:
                existing_values = existing_data_cache[worksheet_title]
                worksheet = worksheet_cache[worksheet_title]
                print(f"  Processing: {worksheet_title} (using cached data)")
            else:
                # Not in the spreadsheet (the worksheet list above is complete) - create it
                print(f"  Creating new worksheet: {worksheet_title}")
                worksheet = spreadsheet.add_worksheet(title=worksheet_title, rows=100, cols=20)
                existing_values = []
                worksheet_cache[worksheet_title] = worksheet
                existing_data_cache[worksheet_title] = existing_values

            # Parse existing data
            if len(existing_values) >= 2:
                headers = existing_values[0]
                existing_df = pd.DataFrame(existing_values[1:], columns=headers)
                existing_df = existing_df[existing_df['Month'] != 'Total'].copy()
            else:
                existing_df = pd.DataFrame({'Month': month_names})
                headers = ['Month']

            # Smart merge logic
            existing_years = set()
            for col in headers:
                if col != 'Month' and col.isdigit():
                    existing_years.add(int(col))

            processing_years = set(year_data.keys()) - set(skip_years or ())   # skipped years keep their existing values
            new_years = processing_years - existing_years
            updating_years = processing_years & existing_years

            print(f"    Existing years: {sorted(existing_years, reverse=True) if existing_years else 'None'}")
            print(f"    Processing: {sorted(processing_years, reverse=True)}")
            print(f"    Updating: {sorted(updating_years, reverse=True) if updating_years else 'None'}")
            print(f"    New: {sorted(new_years, reverse=True) if new_years else 'None'}")

            # Create final year list
            if existing_years:
                existing_year_order = [int(col) for col in headers if col != 'Month' and col.isdigit()]
                final_year_list = existing_year_order.copy()

                for new_year in sorted(new_years, reverse=True):
                    inserted = False
                    for i, existing_year in enumerate(final_year_list):
                        if new_year > existing_year:
                            final_year_list.insert(i, new_year)
                            inserted = True
                            break
                    if not inserted:
                        final_year_list.append(new_year)
            else:
                final_year_list = sorted(processing_years, reverse=True)

            final_headers = ['Month'] + [str(year) for year in final_year_list]

            # Build the final data structure
            final_rows = [final_headers]

            for month_idx, month_name in enumerate(month_names):
                month_num = month_idx + 1
                row = [month_name]

                for year_str in final_headers[1:]:
                    year = int(year_str)

                    if year in processing_years:
                        value = year_data[year].get(month_num, 0)
                        row.append(f"{value:.2f}")
                    else:
                        existing_value = "0.00"
                        if not existing_df.empty:
                            month_rows = existing_df[existing_df['Month'] == month_name]
                            if not month_rows.empty and year_str in existing_df.columns:
                                existing_value = str(month_rows[year_str].iloc[0])
                                if existing_value == '' or existing_value == 'nan' or pd.isna(existing_value):
                                    existing_value = "0.00"
                        row.append(existing_value)

                final_rows.append(row)

            # Add total row
            total_row = ['Total']
            for year_str in final_headers[1:]:
                year = int(year_str)
                if year in processing_years:
                    total = sum(year_data[year].values())
                    total_row.append(f"{total:.2f}")
                else:
                    try:
                        if not existing_df.empty and year_str in existing_df.columns:
                            year_values = pd.to_numeric(existing_df[year_str], errors='coerce').fillna(0)
                            total = float(year_values.sum())
                            total_row.append(f"{total:.2f}")
                        else:
                            total_row.append("0.00")
                    except Exception as ex:
                        print(f"      Warning: Error calculating total for {year_str}: {ex}")
                        total_row.append("0.00")

            final_rows.append(total_row)

            # Store update for batch processing
            updates_to_apply.append((worksheet, final_rows, worksheet_title, new_years, updating_years))

        # ===== ONE request writes every worksheet =====
        print(f"\n📝 Applying {len(updates_to_apply)} worksheet updates in one request...")
        
        batch_data = []
        for worksheet, final_rows, worksheet_title, new_years, updating_years in updates_to_apply:
            rows_to_write = rows_covering_existing(final_rows, existing_data_cache.get(worksheet_title, []))
            
            # Make room first if the new content is bigger than the worksheet's grid (rare)
            need_rows, need_cols = len(rows_to_write), len(rows_to_write[0])
            if need_rows > worksheet.row_count or need_cols > worksheet.col_count:
                worksheet.resize(rows=max(need_rows, worksheet.row_count), cols=max(need_cols, worksheet.col_count))
            
            batch_data.append({'range': f"{quote_title(worksheet_title)}!A1", 'values': rows_to_write})
        
        if batch_data:
            # RAW, starting at A1: what worksheet.update(final_rows) did, for all worksheets at once
            gc.http_client.values_batch_update(spreadsheet.id, {'valueInputOption': 'RAW', 'data': batch_data})
        
        # ===== FIX 4 (kept): no formatting, to save write quota =====
        for idx, (worksheet, final_rows, worksheet_title, new_years, updating_years) in enumerate(updates_to_apply, 1):
            new_years_str = ', '.join([str(year) for year in sorted(new_years, reverse=True)]) if new_years else 'None'
            updated_years_str = ', '.join([str(year) for year in sorted(updating_years, reverse=True)]) if updating_years else 'None'
            print(f"  [{idx}/{len(updates_to_apply)}] {worksheet_title}: Added: [{new_years_str}], Updated: [{updated_years_str}]")

        print(f"\n✓ All data saved to Google Sheets: '{country_code} Electricity Production Data'")
        print(f"URL: {spreadsheet.url}")
        
        print(f"📊 Google Sheets requests so far this run: {SHEETS_STATS['reads']} reads, {SHEETS_STATS['writes']} writes")
        
        return spreadsheet.url

    except Exception as e:
        print(f"✗ Error saving to Google Sheets: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """
    Main function with smart update strategy
    """
    print("=" * 80)
    print("EU ENERGY DATA COLLECTION (SECURED & FUTURE-PROOF)")
    print("=" * 80)
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Collect EU energy data from ENTSO-E')
    parser.add_argument('--update-type', choices=['daily', 'full'], default=None,
                       help='Update type: daily (current year only) or full (all years 2015-present)')
    parser.add_argument('--years', nargs=2, type=int, metavar=('START', 'END'),
                       help='Year range to process (e.g., --years 2020 2023). Overrides --update-type.')
    parser.add_argument('--countries', nargs='+', metavar='COUNTRY',
                   help='Countries to process (e.g. DE FR NO) or EU for aggregate. Leave empty for all.')
    args = parser.parse_args()
    
    # Verify environment variables are set
    api_key = os.environ.get('ENTSOE_API_KEY')
    if not api_key:
        print("\n⚠️  ERROR: ENTSOE_API_KEY environment variable not set!")
        print("   Please set this variable before running the script.")
        sys.exit(1)
    
    google_creds = os.environ.get('GOOGLE_CREDENTIALS_JSON')
    if not google_creds:
        print("\n⚠️  ERROR: GOOGLE_CREDENTIALS_JSON environment variable not set!")
        print("   Please set this variable before running the script.")
        sys.exit(1)
    
    print("✓ Environment variables verified")
    
    # Initialize the client
    client = EntsoePandasClient(api_key=api_key, retry_count=1, timeout=ENTSOE_TIMEOUT_SECONDS)
    
    # Get current date and year (future-proof)
    current_date = datetime.now()
    current_year = current_date.year
    current_day = current_date.day
    
    # Determine update strategy
    if args.years:
        # Manual year range specified (highest priority)
        start_year, end_year = args.years
        if start_year > end_year:
            print(f"\n⚠️  ERROR: Start year ({start_year}) cannot be greater than end year ({end_year})")
            sys.exit(1)
        years_to_analyze = range(start_year, end_year + 1)
        update_type = 'custom'
        print(f"\n📋 Custom year range specified: {start_year}-{end_year}")
    elif args.update_type:
        # Command line argument overrides automatic detection
        update_type = args.update_type
        print(f"\n📋 Update type specified via argument: {update_type}")
        if update_type == 'full':
            years_to_analyze = range(2015, current_year + 1)
        else:  # daily
            years_to_analyze = [current_year]
    else:
        # Automatic detection: 1st of month = full, otherwise = daily
        if current_day == 1:
            update_type = 'full'
            years_to_analyze = range(2015, current_year + 1)
            print(f"\n📅 It's the 1st of the month - Running FULL refresh")
        else:
            update_type = 'daily'
            years_to_analyze = [current_year]
            print(f"\n📅 Running DAILY update (current year only)")
    
    # Print year range info
    if update_type == 'full':
        print(f"Years to process: 2015-{current_year} ({len(list(years_to_analyze))} years)")
    elif update_type == 'custom':
        print(f"Years to process: {list(years_to_analyze)[0]}-{list(years_to_analyze)[-1]} ({len(list(years_to_analyze))} years)")
    else:  # daily
        print(f"Years to process: {current_year} only")
       
    # Define month names in order (January to December)
    month_names = [calendar.month_abbr[i] for i in range(1, 13)]
    
    # Process all data with optimized API calls
    print("\n" + "=" * 80)
    print("STARTING DATA COLLECTION")
    print("=" * 80)

    # Define countries to save (EU aggregate + individual countries)
    all_known_countries = eu_countries + non_eu_countries

    if args.countries is None:
        countries_to_query = eu_countries + non_eu_countries
        countries_to_save = ['EU'] + eu_countries + non_eu_countries
        include_eu_aggregate = True
    else:
        requested = [c.upper() for c in args.countries]
        include_eu_aggregate = 'EU' in requested
        individual_countries = [c for c in requested if c != 'EU']
    
        invalid = [c for c in individual_countries if c not in all_known_countries]
        if invalid:
            print(f"⚠️  Unknown country codes: {invalid}")
            sys.exit(1)
    
        if include_eu_aggregate:
            non_eu_requested = [c for c in individual_countries if c in non_eu_countries]
            countries_to_query = eu_countries + non_eu_requested
            countries_to_save = ['EU'] + individual_countries
        else:
            countries_to_query = individual_countries
            countries_to_save = individual_countries
    
    print(f"\n📋 Countries to query: {countries_to_query}")
    print(f"📋 Countries to save:  {countries_to_save}")
    print(f"📋 EU aggregate:       {'Yes' if include_eu_aggregate else 'No'}")
    print(f"Estimated API calls: ~{len(countries_to_query) * len(list(years_to_analyze))}")

    # NL is fetched from ned.nl instead of ENTSO-E (see ned_client.py), so it
    # needs its own key. Checked here (rather than relying on the deeper
    # try/except in get_all_energy_data_for_country_year) so a missing key
    # halts the whole run before any Google Sheets writes happen -- the same
    # hard-stop-before-processing pattern already used for ENTSOE_API_KEY and
    # GOOGLE_CREDENTIALS_JSON above. A prior run without this check silently
    # wrote zero/undercounted NL data to the live sheet when this key was
    # missing; this check exists specifically to prevent that happening again.
    if 'NL' in countries_to_query and not os.environ.get('NED_API_KEY'):
        print("\n⚠️  ERROR: NED_API_KEY environment variable not set!")
        print("   NL is fetched from ned.nl (not ENTSO-E) and requires this key.")
        print("   Please set this variable before running the script.")
        sys.exit(1)

    saved_urls = {}  # ADD THIS HERE
    
    all_data, failed = process_all_countries_and_years(client, years_to_analyze, countries_to_query, eu_countries)

    # Print basic statistics
    print("\n" + "=" * 80)
    print("DATA COLLECTION SUMMARY")
    print("=" * 80)
    
    for source_name in energy_sources.keys():
        year_data = all_data[source_name]['year_data']
    
        print(f"\n{source_name.upper()}:")
        for year in sorted(year_data.keys()):
            total_production = sum(year_data[year].values())
            print(f"  {year}: {total_production:.0f} GWh ({total_production / 1000:.1f} TWh)")
    
    # Save to Google Sheets with merge capability
    print("\n" + "=" * 80)
    print("SAVING TO GOOGLE SHEETS (WITH MERGE)")
    print("=" * 80)

    for country in countries_to_save:
        print(f"\n📊 Saving {country} data...")
        if country == 'EU':
            # EU is the sum of the EU countries: a year with any failed EU country is not written for EU
            skip_years = {y for (c, y) in failed if c in eu_countries}
        else:
            skip_years = {y for (c, y) in failed if c == country}
        if skip_years:
            print(f"  ⚠ Not writing {sorted(skip_years)} for {country} (collection failed, existing values stay)")
        sheet_url = save_all_data_to_google_sheets_with_merge(all_data, month_names, country_code=country,
                                                              skip_years=skip_years)
        if sheet_url:
            saved_urls[country] = sheet_url
    
    print_sheets_summary()
    print(f"\n" + "=" * 80)
    print("DATA COLLECTION COMPLETE!")
    print("=" * 80)
    print(f"Update type: {update_type}")
    print(f"Processed years: {list(years_to_analyze)}")
    print(f"\nSaved {len(saved_urls)} countries:")
    for country, url in saved_urls.items():
        print(f"  {country}: {url}")
    print("\nUse the plotting script (eu_energy_plotting.py) to generate charts from this data.")

    if failed:
        print("\n" + "=" * 80)
        print(f"❌ {len(failed)} COUNTRY-YEAR(S) COULD NOT BE COLLECTED AND WERE NOT SAVED:")
        print("=" * 80)
        for (country, year), error in sorted(failed.items()):
            print(f"  {country} {year}: {error}")
        print("Existing values in the sheets for these were left unchanged. Run again to retry them.")
        sys.exit(1)


if __name__ == "__main__":
    main()

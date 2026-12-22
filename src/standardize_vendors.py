
#####################################################################
# Script_name: standardize_vendors.py
#
# Objective:
# This script standardizes vendor names using regex normalization,
# performs exact and fuzzy entity matching against a master vendor
# dataset, routes high-confidence matches to PostgreSQL, and exports
# low-confidence matches to a manual review CSV file.
#
# Created by: Abhijith Shibu
#
# Created on: 22-12-2026
#
# Modified on: 22-12-2026
#
# Modified by: Abhijith Shibu
#####################################################################


# Pseudocode:
#
# 1. Read configuration settings and database credentials.
# 2. Create log and output directories.
# 3. Configure console and file logging.
# 4. Connect to PostgreSQL and initialize the schema.
# 5. Load master vendor and invoice CSV files.
# 6. Normalize vendor names using regex.
# 7. Create a normalized master vendor lookup.
# 8. Perform exact and fuzzy vendor matching.
# 9. Route records based on the matching threshold.
# 10. Load results and log execution summary.


# Import required libraries

import configparser
import logging
import pathlib
import re
import sys

import pandas as pd

from rapidfuzz import fuzz, process
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


#####################################################################
# PART A: CONFIGURATION, LOGGING & SCHEMA INITIALIZATION
#####################################################################


# Define base directory

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent


# Load configuration

CONFIG_FILE = BASE_DIR / "config" / "settings.ini"

config = configparser.ConfigParser()

if not CONFIG_FILE.exists():
    raise FileNotFoundError(
        f"Configuration file not found: {CONFIG_FILE}"
    )

config.read(CONFIG_FILE)


# Read database configuration

DB_HOST = config.get("database", "host")
DB_PORT = config.getint("database", "port")
DB_NAME = config.get("database", "dbname")
DB_USER = config.get("database", "user")
DB_PASSWORD = config.get("database", "password")


# Read file paths

MASTER_FILE = BASE_DIR / config.get("paths", "master_vendors_csv")
INVOICE_FILE = BASE_DIR / config.get("paths", "raw_invoices_csv")
SQL_FILE = BASE_DIR / config.get("paths", "sql_init_file")
LOG_FILE = BASE_DIR / config.get("paths", "log_file")
OUTPUT_FILE = BASE_DIR / config.get("paths", "output_file")


# Read matching threshold

AUTO_MATCH_THRESHOLD = config.getfloat(
    "matching",
    "auto_match_threshold"
)


# Create required directories

LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)


# Configure logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            LOG_FILE,
            mode="a",
            encoding="utf-8"
        )
    ],
    force=True
)

logger = logging.getLogger(__name__)


# Function 1: Initialize database schema

def initialize_database(engine):

    """
    Read and execute the SQL initialization script
    inside a database transaction.
    """

    logger.info("STEP 1: Database schema initialization started")

    sql_script = SQL_FILE.read_text(encoding="utf-8")

    with engine.begin() as conn:

        conn.execute(text(sql_script))

    logger.info("Database schema initialized successfully")


#####################################################################
# PART B: REGEX NORMALIZATION ARCHITECTURE
#####################################################################


# Function 2: Normalize vendor names

def normalize_vendor_name(text: str) -> str:

    """
    Standardize vendor names by removing abbreviations,
    corporate suffixes, and unnecessary characters.
    """

    # Convert to lowercase and remove boundary spaces

    text = str(text).lower().strip()

    # Standardize common abbreviations

    text = re.sub(r"\bpharma\b", "pharmaceuticals", text)
    text = re.sub(r"\bres\b", "research", text)

    # Remove corporate legal entity designations

    text = re.sub(
        r"\b(pvt|private|ltd|limited|inc|incorporated|llc|llp|corp|corporation|ag|gmbh)\b",
        "",
        text
    )

    # Remove non-alphanumeric characters

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Collapse multiple spaces into a single space

    text = re.sub(r"\s+", " ", text)

    return text.strip()


#####################################################################
# PART C: FUZZY MATCHING ENGINE & THRESHOLD ROUTING
#####################################################################


# Function 3: Load and normalize master vendors

def load_master_vendors():

    """
    Read the master vendor CSV and generate a dictionary
    containing normalized names and original vendor details.
    """

    logger.info("STEP 2: Loading master vendor records")

    master_df = pd.read_csv(MASTER_FILE)

    required_columns = ["vendor_id", "vendor_name"]

    if not set(required_columns).issubset(master_df.columns):
        raise ValueError(
            "Master vendor CSV must contain vendor_id and vendor_name"
        )

    master_lookup = {}

    for _, row in master_df.iterrows():

        original_name = str(row["vendor_name"])

        normalized_name = normalize_vendor_name(original_name)

        if normalized_name:

            master_lookup[normalized_name] = (
                row["vendor_id"],
                original_name
            )

    if not master_lookup:
        raise ValueError("No valid master vendor records found")

    logger.info(
        "Master vendor records loaded: %d",
        len(master_lookup)
    )

    return master_lookup


# Function 4: Perform exact and fuzzy vendor matching

def match_vendor_invoices(master_lookup):

    """
    Compare incoming invoice vendor names against normalized
    master vendor names and separate automatic matches
    from records requiring manual review.
    """

    logger.info("STEP 3: Vendor matching process started")

    invoice_df = pd.read_csv(INVOICE_FILE)

    required_columns = [
        "invoice_id",
        "raw_vendor_name",
        "invoice_amount_usd",
        "invoice_date"
    ]

    if not set(required_columns).issubset(invoice_df.columns):
        raise ValueError(
            "Invoice CSV is missing one or more required columns"
        )

    master_names = list(master_lookup.keys())

    auto_matched_records = []
    manual_review_records = []

    exact_count = 0
    fuzzy_count = 0

    for _, row in invoice_df.iterrows():

        raw_vendor_name = str(row["raw_vendor_name"])

        normalized_name = normalize_vendor_name(raw_vendor_name)

        matched_vendor_id = None
        matched_vendor_name = None
        similarity_score = 0.0
        match_method = "REJECTED"

        # Check for an exact match first

        if normalized_name in master_lookup:

            matched_vendor_id, matched_vendor_name = (
                master_lookup[normalized_name]
            )

            similarity_score = 100.0
            match_method = "EXACT"

        # If no exact match, perform fuzzy matching

        elif normalized_name:

            result = process.extractOne(
                normalized_name,
                master_names,
                scorer=fuzz.token_sort_ratio
            )

            if result is not None:

                candidate_name, score, _ = result

                matched_vendor_id, matched_vendor_name = (
                    master_lookup[candidate_name]
                )

                similarity_score = round(float(score), 2)
                match_method = "FUZZY"

        # Prepare the invoice record

        record = {
            "invoice_id": row["invoice_id"],
            "raw_vendor_name": raw_vendor_name,
            "matched_vendor_id": matched_vendor_id,
            "matched_vendor_name": matched_vendor_name,
            "similarity_score": similarity_score,
            "match_method": match_method,
            "invoice_amount_usd": row["invoice_amount_usd"],
            "invoice_date": row["invoice_date"]
        }

        # Route based on the configured threshold

        if similarity_score >= AUTO_MATCH_THRESHOLD:

            auto_matched_records.append(record)

            if match_method == "EXACT":
                exact_count += 1

            elif match_method == "FUZZY":
                fuzzy_count += 1

            logger.info(
                "Invoice %s | Vendor: %s | Score: %.2f | Method: %s | AUTO MATCH",
                row["invoice_id"],
                raw_vendor_name,
                similarity_score,
                match_method
            )

        else:

            # Keep the closest candidate for manual verification

            manual_record = record.copy()

            manual_record["match_method"] = "REJECTED"

            manual_review_records.append(manual_record)

            logger.info(
                "Invoice %s | Vendor: %s | Score: %.2f | Method: REJECTED | MANUAL REVIEW",
                row["invoice_id"],
                raw_vendor_name,
                similarity_score
            )

    output_columns = [
        "invoice_id",
        "raw_vendor_name",
        "matched_vendor_id",
        "matched_vendor_name",
        "similarity_score",
        "match_method",
        "invoice_amount_usd",
        "invoice_date"
    ]

    auto_matched_df = pd.DataFrame(
        auto_matched_records,
        columns=output_columns
    )

    manual_review_df = pd.DataFrame(
        manual_review_records,
        columns=output_columns
    )

    return (
        auto_matched_df,
        manual_review_df,
        exact_count,
        fuzzy_count
    )


#####################################################################
# PART D: PERSISTENCE, REVIEW QUEUE EXPORT & DELIVERY
#####################################################################


# Function 5: Load automatic matches into PostgreSQL

def load_matched_invoices(engine, auto_matched_df):

    """
    Clear previous staging records and insert the
    automatically matched invoice records into PostgreSQL.
    """

    logger.info("STEP 4: PostgreSQL staging load started")

    with engine.begin() as conn:

        # Clear previous test run data

        conn.execute(
            text("DELETE FROM stg_standardized_vendor_invoices")
        )

        # Insert new standardized records

        if not auto_matched_df.empty:

            auto_matched_df.to_sql(
                name="stg_standardized_vendor_invoices",
                con=conn,
                if_exists="append",
                index=False
            )

    logger.info(
        "PostgreSQL staging load completed: %d records",
        len(auto_matched_df)
    )


# Function 6: Export manual review records

def export_manual_review(manual_review_df):

    """
    Export unmatched or low-confidence vendor records
    to the manual review CSV file.
    """

    logger.info("STEP 5: Manual review export started")

    manual_review_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    logger.info(
        "Manual review CSV exported successfully: %d records",
        len(manual_review_df)
    )


# Main function

def main():

    """
    Execute the complete vendor standardization pipeline.
    """

    logger.info("===================================================")
    logger.info("Vendor Standardization Pipeline Started")
    logger.info("===================================================")

    engine = None

    try:

        # Create PostgreSQL connection

        database_url = URL.create(
            drivername="postgresql+psycopg2",
            username=DB_USER,
            password=DB_PASSWORD,
            host=DB_HOST,
            port=DB_PORT,
            database=DB_NAME
        )

        engine = create_engine(database_url)

        # Initialize database schema

        initialize_database(engine)

        # Load master vendor records

        master_lookup = load_master_vendors()

        # Perform exact and fuzzy matching

        (
            auto_matched_df,
            manual_review_df,
            exact_count,
            fuzzy_count
        ) = match_vendor_invoices(master_lookup)

        # Load automatic matches into PostgreSQL

        load_matched_invoices(engine, auto_matched_df)

        # Export manual review records

        export_manual_review(manual_review_df)

        # Log execution summary

        total_processed = (
            len(auto_matched_df) + len(manual_review_df)
        )

        logger.info("===================================================")
        logger.info("EXECUTION SUMMARY")
        logger.info("Total invoices processed: %d", total_processed)
        logger.info("Exact matches: %d", exact_count)
        logger.info("Fuzzy automated matches: %d", fuzzy_count)
        logger.info(
            "Manual review routing count: %d",
            len(manual_review_df)
        )
        logger.info("===================================================")

        logger.info(
            "Vendor Standardization Pipeline Completed Successfully"
        )

    except Exception:

        logger.exception(
            "Vendor Standardization Pipeline Failed"
        )

        raise

    finally:

        if engine is not None:
            engine.dispose()


# Execute main function

if __name__ == "__main__":
    main()

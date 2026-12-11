import math
import os
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated

import psycopg
from dotenv import load_dotenv
from mcp.server import MCPServer
from mcp.server.mcpserver import Elicit, Resolve
from psycopg.rows import dict_row
from pydantic import BaseModel


# Claude Desktop can start this script from another folder.
# Find .env beside server.py regardless of the starting folder.
load_dotenv(Path(__file__).with_name(".env"))

server = MCPServer("PropIntel AI")


# ---------------- Shared code ----------------

def connect_to_database():
    """Open a PostgreSQL connection and return rows as dictionaries."""
    return psycopg.connect(
        host="localhost",
        port=5432,
        dbname="postgres",
        user="postgres",
        password=os.environ["DB_PASSWORD"],
        row_factory=dict_row,
    )


def build_filters(location, bedrooms, min_price_lakh, max_price_lakh,
                  include_max_price):
    """Create the WHERE clause and its values for search and count."""
    conditions = []
    values = []

    if location is not None:
        location = location.strip()
        if not location:
            raise ValueError("Enter a locality name or omit the location filter.")

        conditions.append("LOWER(TRIM(location)) = LOWER(%s)")
        values.append(location)

    if bedrooms is not None:
        if bedrooms < 1:
            raise ValueError("Bedrooms must be at least 1.")

        conditions.append("LOWER(TRIM(size)) IN (%s, %s)")
        values.extend([f"{bedrooms} bhk", f"{bedrooms} bedroom"])

    for price in (min_price_lakh, max_price_lakh):
        if price is not None and (not math.isfinite(price) or price < 0):
            raise ValueError("Enter a finite, non-negative price in lakh.")

    if min_price_lakh is not None and max_price_lakh is not None:
        if min_price_lakh > max_price_lakh:
            raise ValueError("Minimum price exceeds maximum price.")

    if min_price_lakh is not None:
        conditions.append("price >= %s")
        values.append(Decimal(str(min_price_lakh)))

    if max_price_lakh is not None:
        if include_max_price:
            conditions.append("price <= %s")
        else:
            conditions.append("price < %s")

        values.append(Decimal(str(max_price_lakh)))

    if conditions:
        return " WHERE " + " AND ".join(conditions), values

    return "", values


# ---------------- Tool 1: Search properties ----------------

@server.tool()
def search_properties(
    location: str | None = None,
    bedrooms: int | None = None,
    min_price_lakh: float | None = None,
    max_price_lakh: float | None = None,
    include_max_price: bool = True,
    page_size: int = 20,
    offset: int = 0,
) -> dict:
    """Search historical Bengaluru housing records, cheapest first.
    All filters are optional. Location is an exact locality ignoring case.
    Prices are in lakh rupees. For strictly 'under', set include_max_price=False.
    For more results, keep the filters and use the returned next_offset.
    """
    if not 1 <= page_size <= 100:
        raise ValueError("Page size must be between 1 and 100.")
    if offset < 0:
        raise ValueError("Offset must be zero or greater.")

    where_clause, values = build_filters(
        location, bedrooms, min_price_lakh, max_price_lakh, include_max_price
    )

    query = """
        SELECT property_id, location, size AS layout,
               price AS price_lakh, total_sqft AS recorded_area
        FROM propintel.properties_dedup
    """
    query += where_clause
    query += " ORDER BY price, property_id LIMIT %s OFFSET %s"

    # Read one extra row to find out whether another page exists.
    values.extend([page_size + 1, offset])

    with connect_to_database() as connection:
        rows = connection.execute(query, values).fetchall()

    next_offset = None
    if len(rows) > page_size:
        next_offset = offset + page_size

    return {
        "properties": rows[:page_size],
        "next_offset": next_offset,
    }


# ---------------- Tool 2: Count properties ----------------

@server.tool()
def count_properties(
    location: str | None = None,
    bedrooms: int | None = None,
    min_price_lakh: float | None = None,
    max_price_lakh: float | None = None,
    include_max_price: bool = True,
) -> int:
    """Count all matching historical Bengaluru property records.
    Use the same filters as search_properties. No filters means count every row.
    """
    where_clause, values = build_filters(
        location, bedrooms, min_price_lakh, max_price_lakh, include_max_price
    )

    query = "SELECT COUNT(*) AS total FROM propintel.properties_dedup"
    query += where_clause

    with connect_to_database() as connection:
        row = connection.execute(query, values).fetchone()

    return row["total"]


# ---------------- Tool 3: Compare two properties ----------------

@server.tool()
def compare_properties(first_id: int, second_id: int) -> dict:
    """Compare two property IDs by locality, layout, price and recorded area.
    Preserve area ranges and flag missing or ambiguous fields.
    """
    if first_id == second_id:
        raise ValueError("Choose two different property IDs.")

    query = """
        SELECT property_id, location, size AS layout,
               price AS price_lakh, total_sqft AS recorded_area
        FROM propintel.properties_dedup
        WHERE property_id IN (%s, %s)
    """

    with connect_to_database() as connection:
        rows = connection.execute(query, (first_id, second_id)).fetchall()

    # Look up each result by ID so the response follows the user's order.
    properties_by_id = {}
    for row in rows:
        properties_by_id[row["property_id"]] = row

    for property_id in (first_id, second_id):
        if property_id not in properties_by_id:
            raise ValueError(f"Property ID {property_id} was not found.")

    first = properties_by_id[first_id]
    second = properties_by_id[second_id]
    notes = []

    for record in (first, second):
        property_id = record["property_id"]

        for field in ("location", "layout", "recorded_area"):
            if not (record[field] or "").strip():
                notes.append(f"Property {property_id}: {field} is missing.")

        area = (record["recorded_area"] or "").strip()
        if area:
            try:
                area_number = Decimal(area)
                if not area_number.is_finite() or area_number <= 0:
                    notes.append(f"Property {property_id}: check area '{area}'.")
            except InvalidOperation:
                notes.append(
                    f"Property {property_id}: '{area}' needs interpretation "
                    "before making a numeric area comparison."
                )

    return {
        "first_property": first,
        "second_property": second,
        "price_difference_lakh": abs(first["price_lakh"] - second["price_lakh"]),
        "notes": notes,
    }


# ---------------- Tool 4: Estimate monthly EMI ----------------

@server.tool()
def estimate_home_loan_emi(
    price_lakh: float,
    down_payment_lakh: float,
    annual_rate_percent: float,
    years: int,
) -> dict:
    """Estimate a fixed-rate loan's monthly payment in rupees.
    Obtain all four inputs from the user or a selected property.
    Use an annual percentage rate, for example 8.5 for 8.5%.
    The estimate excludes fees and taxes.
    """
    amounts = (price_lakh, down_payment_lakh, annual_rate_percent)
    if not all(math.isfinite(amount) for amount in amounts):
        raise ValueError("All amounts and the interest rate must be finite.")
    if price_lakh <= 0:
        raise ValueError("Property price must be positive.")
    if not 0 <= down_payment_lakh <= price_lakh:
        raise ValueError("Down payment must be between zero and the price.")
    if years <= 0 or annual_rate_percent < 0:
        raise ValueError("Enter a positive term and a non-negative rate.")

    principal = (price_lakh - down_payment_lakh) * 100_000
    months = years * 12
    monthly_rate = annual_rate_percent / 100 / 12

    if monthly_rate == 0:
        monthly_emi = principal / months
    else:
        # Numerically stable form of 1 - (1 + monthly_rate) ** (-months).
        denominator = -math.expm1(-months * math.log1p(monthly_rate))
        monthly_emi = principal * monthly_rate / denominator

    return {
        "loan_amount_rupees": round(principal, 2),
        "number_of_payments": months,
        "estimated_monthly_emi_rupees": round(monthly_emi, 2),
        "estimated_total_interest_rupees": round(monthly_emi * months - principal, 2),
    }


# ---------------- Tool 5: Create a viewing request ----------------

class ViewingApproval(BaseModel):
    approve: bool


async def ask_viewing_approval(
    property_id: int, preferred_time: datetime
) -> ViewingApproval | Elicit[ViewingApproval]:
    """Check the request details before asking the user for approval."""
    if preferred_time.utcoffset() is None:
        raise ValueError("Include a time zone, for example +05:30 for India.")
    if preferred_time <= datetime.now(timezone.utc):
        raise ValueError("Choose a future viewing time.")

    with connect_to_database() as connection:
        property_row = connection.execute(
            """
            SELECT location, size
            FROM propintel.properties_dedup
            WHERE property_id = %s
            """,
            (property_id,),
        ).fetchone()

    if property_row is None:
        raise ValueError(f"Property ID {property_id} was not found.")

    return Elicit(
        f"Save a viewing request for property {property_id} "
        f"({property_row['location']}, {property_row['size']}) "
        f"at {preferred_time.isoformat()}? Seller availability is unverified.",
        ViewingApproval,
    )


@server.tool()
async def create_viewing_request(
    property_id: int,
    preferred_time: datetime,
    approval: Annotated[ViewingApproval, Resolve(ask_viewing_approval)],
) -> dict:
    """Save a local viewing request after explicit user approval.
    Supply a property ID and a future date/time with its time-zone offset.
    The seller must confirm actual availability separately.
    """
    if not approval.approve:
        return {"status": "not_saved"}

    if preferred_time <= datetime.now(timezone.utc):
        raise ValueError("The selected time has passed. Choose a future time.")

    with connect_to_database() as connection:
        row = connection.execute(
            """
            INSERT INTO propintel.viewing_requests (property_id, preferred_time)
            VALUES (%s, %s)
            ON CONFLICT (property_id, preferred_time) DO NOTHING
            RETURNING request_id
            """,
            (property_id, preferred_time),
        ).fetchone()

        if row is None:
            existing = connection.execute(
                """
                SELECT request_id
                FROM propintel.viewing_requests
                WHERE property_id = %s AND preferred_time = %s
                """,
                (property_id, preferred_time),
            ).fetchone()
            return {
                "status": "already_requested",
                "request_id": existing["request_id"],
            }

    return {"status": "requested", "request_id": row["request_id"]}


if __name__ == "__main__":
    server.run(transport="stdio")
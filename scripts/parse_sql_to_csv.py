"""Parse the Hospital_Management_System.sql dump into per-table CSV files.

The dump uses SQL Server-style `Insert Into <Table> Values (...), (...), ...;`
blocks (some tables have multiple such blocks). Values are parsed respecting
single-quoted strings that may contain commas (e.g. addresses).
"""
import csv
import io
import re
from pathlib import Path

RAW_SQL = Path(__file__).resolve().parent.parent / "data" / "raw" / "Hospital_Management_System.sql"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Column names taken directly from the CREATE TABLE statements in the dump.
SCHEMA = {
    "Department": ["dept_Id", "dept_Name"],
    "Room": ["room_No", "dept_Id", "room_Type"],
    "Doctor": ["doct_Id", "dept_Id", "FName", "LName", "Gender", "contact_No", "surgeon_Type", "office_No"],
    "Nurse": ["nurse_Id", "dept_Id", "FName", "LName", "Gender", "contact_No"],
    "Helpers": ["helper_Id", "dept_Id", "FName", "LName", "Gender", "contact_No"],
    "Ward": ["ward_No", "ward_Name", "dept_Id"],
    "Bed": ["bed_No", "ward_No"],
    "Patients": ["patient_Id", "FName", "LName", "Gender", "Date_Of_Birth", "contact_No", "pt_Address"],
    "BedRecords": ["admission_Id", "bed_No", "patient_Id", "nurse_Id", "helper_Id", "admission_Date", "discharge_Date", "amount", "mode_of_payment"],
    "RoomRecords": ["admisson_ID", "room_no", "patient_Id", "nurse_Id", "helper_Id", "admission_Date", "discharge_Date", "amount", "mode_of_payment"],
    "Appointment": ["appoIntment_Id", "patient_Id", "doct_Id", "reason", "appointment_Date", "payment_amount", "mode_of_payment", "mode_of_appointment", "appointment_status"],
    "MedicalRecord": ["record_Id", "doct_Id", "patient_Id", "visit_Date", "curr_Weight", "curr_height", "curr_Blood_Pressure", "curr_Temp_F", "diagnosis", "treatment", "next_Visit"],
    "StaffShift": ["shift_Id", "doct_Id", "nurse_Id", "helper_Id", "shift_Date", "shift_Start", "shift_End"],
    "SurgeryRecord": ["surgery_Id", "patient_Id", "surgeon_Id", "surgery_Type", "surgery_Date", "start_Time", "end_Time", "room_no", "notes", "nurse_Id", "helper_Id"],
}


def extract_insert_blocks(sql_text: str):
    """Yield (table_name, block_text) for every `Insert Into X Values ...` block.

    Some blocks in this dump are not terminated with a trailing `;`, so blocks
    are delimited by the position of the *next* `Insert Into` (or `GO`/EOF)
    rather than by semicolons.
    """
    header_pattern = re.compile(r"Insert Into\s+(\w+)\s*\r?\n\s*Values\s*\r?\n", re.IGNORECASE)
    headers = list(header_pattern.finditer(sql_text))
    for i, m in enumerate(headers):
        table = m.group(1)
        start = m.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(sql_text)
        body = sql_text[start:end]
        # Trim a trailing GO statement / semicolon if present.
        body = re.sub(r"\r?\n\s*GO\s*\r?\n?\s*$", "", body, flags=re.IGNORECASE)
        yield table, body


def parse_tuples(block_text: str):
    """Parse a block of `(v1, v2, ...),\n(v1, v2, ...),\n...` into list of value-lists."""
    tuple_pattern = re.compile(r"\((.*?)\)\s*[,;]?\s*$", re.MULTILINE)
    rows = []
    for tm in tuple_pattern.finditer(block_text):
        inner = tm.group(1)
        reader = csv.reader(io.StringIO(inner), quotechar="'", skipinitialspace=True)
        row = next(reader)
        cleaned = []
        for v in row:
            v = v.strip()
            if v.upper() == "NULL":
                cleaned.append("")
            else:
                cleaned.append(v)
        rows.append(cleaned)
    return rows


def main():
    sql_text = RAW_SQL.read_text(encoding="utf-8", errors="replace")
    data_by_table = {t: [] for t in SCHEMA}

    for table, block in extract_insert_blocks(sql_text):
        if table not in SCHEMA:
            print(f"WARNING: unknown table {table}, skipping")
            continue
        rows = parse_tuples(block)
        data_by_table[table].extend(rows)

    for table, cols in SCHEMA.items():
        rows = data_by_table[table]
        out_path = OUT_DIR / f"{table}.csv"
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            n_bad = 0
            for row in rows:
                if len(row) != len(cols):
                    n_bad += 1
                    print(f"  MALFORMED in {table} (expected {len(cols)}, got {len(row)}): {row}")
                    continue
                writer.writerow(row)
        print(f"{table}: {len(rows)} rows parsed, {n_bad} malformed, -> {out_path.name}")


if __name__ == "__main__":
    main()

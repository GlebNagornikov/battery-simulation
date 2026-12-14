CREATE TABLE IF NOT EXISTS batteries (
    id INTEGER PRIMARY KEY,
    is_deleted INTEGER NOT NULL DEFAULT 0 CHECK (is_deleted IN (0,1)),
    name TEXT NOT NULL CHECK (length(trim(name)) > 0),
    location TEXT NOT NULL CHECK (length(trim(location)) > 0),
    capacity_kwh REAL NOT NULL CHECK (capacity_kwh > 0),
    max_charge_kw REAL NOT NULL CHECK (max_charge_kw > 0),
    max_discharge_kw REAL NOT NULL CHECK (max_discharge_kw > 0),
    soc_min_percent REAL NOT NULL CHECK (soc_min_percent >= 0),
    soc_max_percent REAL NOT NULL CHECK (soc_max_percent <= 100 AND soc_max_percent > soc_min_percent),
    charge_efficiency REAL NOT NULL CHECK (charge_efficiency > 0 AND charge_efficiency <= 1),
    discharge_efficiency REAL NOT NULL CHECK (discharge_efficiency > 0 AND discharge_efficiency <= 1)
) STRICT;

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    request_id TEXT NOT NULL UNIQUE,
    created_utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    battery_id INTEGER NOT NULL REFERENCES batteries(id),
    snapshot_json TEXT NOT NULL CHECK (json_valid(snapshot_json)),
    series TEXT NOT NULL,
    data_sha256 TEXT NOT NULL,
    start_utc TEXT NOT NULL,
    end_utc TEXT NOT NULL CHECK (end_utc > start_utc),
    mode TEXT NOT NULL CHECK (mode IN ('archive','recommendation')),
    versions_json TEXT NOT NULL CHECK (json_valid(versions_json)),
    limit_kw REAL NOT NULL CHECK (limit_kw >= 0),
    initial_soc_percent REAL NOT NULL CHECK (
        initial_soc_percent BETWEEN json_extract(snapshot_json,'$.battery.soc_min_percent')
                                AND json_extract(snapshot_json,'$.battery.soc_max_percent'))
) STRICT;

CREATE TABLE IF NOT EXISTS steps (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    origin_utc TEXT NOT NULL,
    method TEXT NOT NULL CHECK (method IN ('weekly','mlp')),
    plan_json TEXT NOT NULL CHECK (json_valid(plan_json) AND json_array_length(plan_json) = 16),
    forecast_kw REAL NOT NULL,
    charge_kw REAL NOT NULL CHECK (charge_kw >= 0),
    discharge_kw REAL NOT NULL CHECK (discharge_kw >= 0),
    after_kwh REAL NOT NULL CHECK (after_kwh >= 0),
    loss_kwh REAL NOT NULL CHECK (loss_kwh >= 0),
    actual_load_kw REAL,
    grid_kw REAL,
    export_kwh REAL,
    above_limit_kw REAL,
    PRIMARY KEY (run_id, origin_utc, method),
    CHECK (charge_kw = 0 OR discharge_kw = 0),
    CHECK ((actual_load_kw IS NULL) = (grid_kw IS NULL)
       AND (actual_load_kw IS NULL) = (export_kwh IS NULL)
       AND (actual_load_kw IS NULL) = (above_limit_kw IS NULL))
) STRICT;

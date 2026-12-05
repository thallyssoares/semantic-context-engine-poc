-- Schema FD Test — independent from original ground truth
-- Functional dependencies verified: product_id → department, category, subcategory, brand
-- Functional dependencies verified: (store_id, product_id, day) → revenue, revenue_gross, orders
CREATE TABLE sales (
    day DATE NOT NULL,
    store_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    channel VARCHAR NOT NULL,
    revenue DECIMAL(12, 2) NOT NULL,
    revenue_gross DECIMAL(12, 2),
    orders INTEGER NOT NULL,
    average_ticket DECIMAL(12, 2) NOT NULL
);

CREATE TABLE stores (
    store_id INTEGER PRIMARY KEY,
    region VARCHAR NOT NULL,
    district VARCHAR NOT NULL
);

CREATE TABLE monthly_targets (
    month DATE NOT NULL,
    store_id INTEGER NOT NULL,
    target DECIMAL(12, 2) NOT NULL,
    PRIMARY KEY (month, store_id)
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    department VARCHAR NOT NULL,
    category VARCHAR NOT NULL,
    subcategory VARCHAR,
    brand VARCHAR
);

CREATE TABLE daily_inventory (
    day DATE NOT NULL,
    store_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    on_hand INTEGER NOT NULL,
    snapshot_at TIMESTAMP NOT NULL,
    PRIMARY KEY (day, store_id, product_id)
);

CREATE TABLE events (
    event_id INTEGER PRIMARY KEY,
    event_type VARCHAR NOT NULL,
    occurred_at TIMESTAMP NOT NULL,
    payload JSON NOT NULL
);

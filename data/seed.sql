-- Canonical SCE seed data for PoC
-- Sales table
INSERT INTO sales (day, store_id, product_id, channel, revenue) VALUES
('2026-03-01', 1, 11, 'web', 100),
('2026-03-01', 1, 11, 'store', 60),
('2026-03-02', 1, 12, 'web', 40),
('2026-03-02', 2, 11, 'store', 200);

-- Stores table
INSERT INTO stores (store_id, region) VALUES
(1, 'north'),
(2, 'south');

-- Monthly targets table
INSERT INTO monthly_targets (month, store_id, target) VALUES
('2026-03-01', 1, 150),
('2026-03-01', 2, 250);

-- Events table
INSERT INTO events (event_type, payload) VALUES
('purchase', 'daily_summary'),
('lookup', 'inventory_check');

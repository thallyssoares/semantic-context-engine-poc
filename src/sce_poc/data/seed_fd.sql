-- Phase 3 synthetic seed data with multiple products, real branching, and 8 sales rows
-- Products span full hierarchy branches: electronics (dept=home, category=kitchen, subcategory=cookware, brand=plainware)
-- and clothing (dept=home, category=storage, subcategory=containers, brand=plainware)
-- Also includes accessories and reduced-subcategory products

INSERT INTO products VALUES
  (11, 'home', 'kitchen', 'cookware', 'plainware'),
  (12, 'home', 'kitchen', 'cookware', 'brandA'),
  (13, 'home', 'kitchen', 'cookware', 'brandB'),
  (14, 'home', 'storage', 'containers', 'plainware'),
  (15, 'home', 'storage', 'containers', 'brandC'),
  (16, 'home', 'accessories', NULL, 'brandD'),
  (17, 'home', 'accessories', 'gadgets', 'brandE'),
  (18, 'tools', 'hand', NULL, 'brandF');

-- 8 sales rows covering multiple days, stores, products, and channels
INSERT INTO sales VALUES
  ('2026-03-01', 1, 11, 'web',   100, 110, 2, 50),
  ('2026-03-01', 1, 12, 'web',    80,  88, 3, 27),
  ('2026-03-01', 1, 13, 'store',  60,  66, 2, 30),
  ('2026-03-02', 1, 11, 'web',   120, 132, 4, 30),
  ('2026-03-02', 1, 14, 'store', 150, NULL, 5, 30),
  ('2026-03-02', 2, 15, 'web',    90,  99, 3, 30),
  ('2026-03-03', 2, 16, 'store',  70, NULL, 2, 35),
  ('2026-03-03', 2, 18, 'web',    50,  55, 1, 50);

-- 8 stores covering different regions and districts
INSERT INTO stores VALUES
  (1, 'north', 'north-1'),
  (2, 'south', 'south-1'),
  (3, 'east',   'east-1'),
  (4, 'west',   'west-1');

-- 8 daily_inventory rows covering the sales period
INSERT INTO daily_inventory VALUES
  ('2026-03-01', 1, 11, 8, '2026-03-01 23:59:00'),
  ('2026-03-01', 1, 12, 5, '2026-03-01 23:59:00'),
  ('2026-03-01', 1, 13, 3, '2026-03-01 23:59:00'),
  ('2026-03-02', 1, 11, 6, '2026-03-02 23:59:00'),
  ('2026-03-02', 1, 14, 0, '2026-03-02 23:59:00'),
  ('2026-03-02', 2, 15, 4, '2026-03-02 23:59:00'),
  ('2026-03-03', 2, 16, 2, '2026-03-03 23:59:00'),
  ('2026-03-03', 2, 18, 1, '2026-03-03 23:59:00');

-- 8 events related to the synthetic demo
INSERT INTO events VALUES
  (1, 'purchase', '2026-03-01 10:00:00', '{"store_id":1,"product_id":11,"campaign":"spring"}'),
  (2, 'purchase', '2026-03-01 14:00:00', '{"store_id":1,"product_id":12,"campaign":"spring"}'),
  (3, 'purchase', '2026-03-02 09:00:00', '{"store_id":1,"product_id":11,"campaign":"summer"}'),
  (4, 'out_of_stock', '2026-03-02 09:30:00', '{"store_id":1,"product_id":14,"alert_level":"high"}'),
  (5, 'lookup', '2026-03-02 11:00:00', '{"store_id":2,"query":"synthetic-demo"}'),
  (6, 'purchase', '2026-03-03 10:00:00', '{"store_id":2,"product_id":16,"campaign":"fall"}'),
  (7, 'restock', '2026-03-03 14:00:00', '{"store_id":2,"product_id":18,"quantity":50}'),
  (8, 'lookup', '2026-03-03 15:00:00', '{"store_id":1,"query":"validation"}');

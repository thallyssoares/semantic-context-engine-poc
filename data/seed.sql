INSERT INTO sales VALUES
  ('2026-03-01', 1, 11, 'web',   100, 110, 2, 50),
  ('2026-03-01', 1, 11, 'store',  60, NULL, 1, 60),
  ('2026-03-02', 1, 12, 'web',    40,  44, 4, 10),
  ('2026-03-02', 2, 11, 'store', 200, NULL, 5, 40);

INSERT INTO stores VALUES
  (1, 'north', 'north-1'),
  (2, 'south', 'south-1');

INSERT INTO monthly_targets VALUES
  ('2026-03-01', 1, 150),
  ('2026-03-01', 2, 250);

INSERT INTO products VALUES
  (11, 'home', 'kitchen', 'cookware', 'plainware'),
  (12, 'home', 'storage', 'containers', 'plainware');

INSERT INTO daily_inventory VALUES
  ('2026-03-01', 1, 11, 8, '2026-03-01 23:59:00'),
  ('2026-03-02', 1, 11, 6, '2026-03-02 23:59:00'),
  ('2026-03-02', 1, 12, 0, '2026-03-02 23:59:00'),
  ('2026-03-02', 2, 11, 3, '2026-03-02 23:59:00');

INSERT INTO events VALUES
  (1, 'purchase', '2026-03-01 10:00:00', '{"store_id":1,"product_id":11,"campaign":"spring"}'),
  (2, 'out_of_stock', '2026-03-02 09:00:00', '{"store_id":1,"product_id":12,"alert_level":"high"}'),
  (3, 'lookup', '2026-03-02 11:00:00', '{"store_id":2,"query":"synthetic-demo"}');

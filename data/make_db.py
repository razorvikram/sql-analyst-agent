"""Generate a seeded, realistic e-commerce SQLite database (no external download).

Tables: customers, products, orders, order_items, payments, returns, marketing_spend.
Built-in patterns so analytics questions have real answers: festive-season (Oct-Nov) sales
peaks, metro vs tier-2 cities, a few products with high return rates, and repeat buyers.

    python data/make_db.py            # writes data/shop.db
"""
from __future__ import annotations

import random
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

SEED = 7
CITIES = [("Chennai", "Tamil Nadu", "metro"), ("Bengaluru", "Karnataka", "metro"),
          ("Hyderabad", "Telangana", "metro"), ("Mumbai", "Maharashtra", "metro"),
          ("Delhi", "Delhi", "metro"), ("Pune", "Maharashtra", "tier2"),
          ("Coimbatore", "Tamil Nadu", "tier2"), ("Kochi", "Kerala", "tier2"),
          ("Jaipur", "Rajasthan", "tier2"), ("Madurai", "Tamil Nadu", "tier2")]
CATEGORIES = {
    "Electronics": [("Wireless Earbuds", 1999), ("Smart Watch", 3499), ("Power Bank 20000mAh", 1499),
                    ("Bluetooth Speaker", 2499), ("USB-C Charger", 799), ("Laptop Stand", 1299)],
    "Home & Kitchen": [("Air Fryer", 5499), ("Mixer Grinder", 3299), ("Steel Water Bottle", 499),
                       ("Non-stick Pan", 899), ("LED Desk Lamp", 1099)],
    "Fashion": [("Cotton Kurta", 899), ("Running Shoes", 2799), ("Denim Jacket", 1999),
                ("Silk Saree", 4599), ("Leather Wallet", 699)],
    "Books": [("Python for Data Analysis", 1199), ("Atomic Habits", 499), ("Ponniyin Selvan Set", 1499),
              ("Statistics Handbook", 899)],
    "Beauty": [("Sunscreen SPF50", 449), ("Herbal Shampoo", 299), ("Face Serum", 799)],
}
HIGH_RETURN = {"Running Shoes", "Denim Jacket", "Smart Watch"}  # sizing / expectation mismatch
CHANNELS = ["organic", "paid_search", "social", "email", "referral"]
PAY_METHODS = ["UPI", "UPI", "UPI", "card", "card", "netbanking", "cod"]
FIRST = ["Arun", "Priya", "Karthik", "Divya", "Rahul", "Sneha", "Vikash", "Meena", "Suresh", "Anjali",
         "Ravi", "Lakshmi", "Ajay", "Pooja", "Ganesh", "Kavya", "Manoj", "Nisha", "Sanjay", "Deepa"]
LAST = ["Kumar", "Sharma", "Reddy", "Iyer", "Nair", "Patel", "Rao", "Singh", "Menon", "Das"]

SCHEMA = """
CREATE TABLE customers (
  customer_id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT NOT NULL, state TEXT NOT NULL,
  city_tier TEXT NOT NULL CHECK (city_tier IN ('metro','tier2')),
  signup_date DATE NOT NULL, acquisition_channel TEXT NOT NULL
);
CREATE TABLE products (
  product_id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
  list_price REAL NOT NULL, cost_price REAL NOT NULL
);
CREATE TABLE orders (
  order_id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
  order_date DATE NOT NULL, status TEXT NOT NULL CHECK (status IN ('delivered','cancelled','returned')),
  discount_pct REAL NOT NULL DEFAULT 0
);
CREATE TABLE order_items (
  order_item_id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL REFERENCES orders(order_id),
  product_id INTEGER NOT NULL REFERENCES products(product_id), quantity INTEGER NOT NULL,
  unit_price REAL NOT NULL
);
CREATE TABLE payments (
  payment_id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL REFERENCES orders(order_id),
  method TEXT NOT NULL, amount REAL NOT NULL, paid_date DATE NOT NULL
);
CREATE TABLE returns (
  return_id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL REFERENCES orders(order_id),
  product_id INTEGER NOT NULL REFERENCES products(product_id), reason TEXT NOT NULL,
  return_date DATE NOT NULL
);
CREATE TABLE marketing_spend (
  month TEXT NOT NULL, channel TEXT NOT NULL, spend REAL NOT NULL, PRIMARY KEY (month, channel)
);
CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_orders_date ON orders(order_date);
CREATE INDEX idx_items_order ON order_items(order_id);
"""


def build(path: Path, n_customers: int = 1500, n_orders: int = 9000) -> Path:
    rng = random.Random(SEED)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)

    products, pid = [], 0
    for cat, items in CATEGORIES.items():
        for name, price in items:
            pid += 1
            margin = rng.uniform(0.25, 0.45)
            products.append((pid, name, cat, float(price), round(price * (1 - margin), 2)))
    con.executemany("INSERT INTO products VALUES (?,?,?,?,?)", products)

    start, end = date(2024, 1, 1), date(2025, 12, 31)
    span = (end - start).days
    customers = []
    for cid in range(1, n_customers + 1):
        city, state, tier = rng.choices(CITIES, weights=[14, 14, 12, 12, 10, 8, 8, 7, 8, 7])[0]
        signup = start + timedelta(days=rng.randint(0, span - 30))
        customers.append((cid, f"{rng.choice(FIRST)} {rng.choice(LAST)}", city, state, tier,
                          signup.isoformat(), rng.choices(CHANNELS, weights=[35, 25, 20, 10, 10])[0]))
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?,?)", customers)

    # Heavy-tailed repeat buying: a minority of customers place most orders.
    buyer_weights = [rng.paretovariate(1.6) for _ in customers]
    month_boost = {1: 0.8, 2: 0.8, 3: 0.9, 4: 0.9, 5: 0.9, 6: 0.9, 7: 1.0, 8: 1.1, 9: 1.1,
                   10: 1.8, 11: 1.6, 12: 1.2}  # Diwali / festive peak
    order_rows, item_rows, pay_rows, ret_rows = [], [], [], []
    item_id = pay_id = ret_id = 0
    for oid in range(1, n_orders + 1):
        c = rng.choices(customers, weights=buyer_weights)[0]
        signup = date.fromisoformat(c[5])
        while True:
            d = signup + timedelta(days=rng.randint(0, max(1, (end - signup).days)))
            if rng.random() < month_boost[d.month] / 1.8:
                break
        discount = rng.choice([0, 0, 0, 5, 10, 15, 20]) if d.month in (10, 11) else rng.choice([0, 0, 0, 0, 5, 10])
        lines = rng.choices([1, 2, 3, 4], weights=[55, 28, 12, 5])[0]
        chosen = rng.sample(products, lines)
        status = "cancelled" if rng.random() < 0.05 else "delivered"
        returned_product = None
        for p in chosen:
            p_return = 0.22 if p[1] in HIGH_RETURN else 0.04
            if status == "delivered" and returned_product is None and rng.random() < p_return:
                returned_product = p
        if returned_product:
            status = "returned"
        order_rows.append((oid, c[0], d.isoformat(), status, float(discount)))
        total = 0.0
        for p in chosen:
            item_id += 1
            qty = rng.choices([1, 2, 3], weights=[80, 15, 5])[0]
            unit = round(p[3] * (1 - discount / 100), 2)
            total += qty * unit
            item_rows.append((item_id, oid, p[0], qty, unit))
        if status != "cancelled":
            pay_id += 1
            pay_rows.append((pay_id, oid, rng.choice(PAY_METHODS), round(total, 2), d.isoformat()))
        if returned_product:
            ret_id += 1
            reason = rng.choice(["size issue", "not as described", "defective"] if returned_product[1] in HIGH_RETURN
                                else ["defective", "changed mind", "late delivery"])
            ret_rows.append((ret_id, oid, returned_product[0], reason,
                             (d + timedelta(days=rng.randint(3, 15))).isoformat()))
    con.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", order_rows)
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)", item_rows)
    con.executemany("INSERT INTO payments VALUES (?,?,?,?,?)", pay_rows)
    con.executemany("INSERT INTO returns VALUES (?,?,?,?,?)", ret_rows)

    spend = []
    for y in (2024, 2025):
        for m in range(1, 13):
            for ch, base in [("paid_search", 180000), ("social", 120000), ("email", 20000),
                             ("referral", 30000)]:
                spend.append((f"{y}-{m:02d}", ch, round(base * month_boost[m] * rng.uniform(0.85, 1.15), 2)))
    con.executemany("INSERT INTO marketing_spend VALUES (?,?,?)", spend)
    con.commit()
    con.close()
    return path


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("shop.db")
    print("wrote", build(out))

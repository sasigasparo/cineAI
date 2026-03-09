import sqlite3
from auth.database import init_db

# Ricrea il database
init_db()

# Verifica lo schema
conn = sqlite3.connect('data/users.db')
cursor = conn.cursor()
cursor.execute("PRAGMA table_info(users)")
columns = cursor.fetchall()
print('\nSchema della tabella users:')
for col in columns:
    print(f'  {col[1]} ({col[2]})')
conn.close()
